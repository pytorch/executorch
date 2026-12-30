# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.arm._passes import (
    DecomposeEinsumPass,
    DecomposeIndexCopyPass,
    DecomposeMatmulPass,
    DecomposeScaledDotProductAttentionPass,
    DecomposeSDPAWithRegularSoftmaxPass,
)
from executorch.backends.arm._passes.get_decomposition_pass import GetDecompositionPass
from executorch.backends.cortex_m.quantizer.node_finders import SDPAFinder


@pytest.mark.parametrize("strict", [False, True])
def test_nested_decomposition_preserves_sdpa_provenance(strict):
    class DecomposeSilu(GetDecompositionPass):
        targeted_ops = [torch.ops.aten.silu.default]

    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.silu(x)

    inputs = (torch.randn(1, 2, 3, 4),)
    graph_module = torch.export.export(Model(), inputs, strict=strict).module()
    parent = next(
        node
        for node in graph_module.graph.nodes
        if node.target == torch.ops.aten.silu.default
    )
    ancestry = [("attention", torch.ops.aten.scaled_dot_product_attention.default)]
    parent.meta["source_fn_stack"] = ancestry
    parent.meta["debug_handle"] = None
    parent_identity = (parent.name, parent.target)
    expected = graph_module(*inputs)
    DecomposeSilu()(graph_module)
    children = list(SDPAFinder().find_nodes(graph_module))
    assert len(children) >= 2
    for child in children:
        assert "debug_handle" not in child.meta
        assert child.meta["source_fn_stack"] == [
            *ancestry,
            parent_identity,
            (child.name, child.target),
        ]
    torch.testing.assert_close(graph_module(*inputs), expected)


@pytest.mark.parametrize("supply_handles", [True, False])
def test_traced_decomposition_inherits_model_origin(supply_handles):
    class Model(torch.nn.Module):
        def forward(self, x, y, indices, updates):
            product = torch.matmul(x, y)
            permuted = torch.einsum("bhij->bhji", product)
            return torch.index_copy(permuted, 2, indices, updates).relu()

    inputs = (
        torch.randn(2, 1, 3, 4),
        torch.randn(1, 3, 4, 5),
        torch.tensor([0, 3]),
        torch.randn(2, 3, 2, 3),
    )
    gm = torch.export.export(Model(), inputs).module()
    expected = gm(*inputs)
    for original in gm.graph.nodes:
        original.meta["debug_handle"] = 90
    for handle, pass_type in enumerate(
        (DecomposeMatmulPass, DecomposeEinsumPass, DecomposeIndexCopyPass)
    ):
        (parent,) = (n for n in gm.graph.nodes if n.target in pass_type.targeted_ops)
        if supply_handles:
            parent.meta["debug_handle"] = handle
        else:
            del parent.meta["debug_handle"]
        parent.meta["stack_trace"] = f"model traceback for {parent.name}"
        parent.meta["output_qparams"] = {0: "parent only"}
        parent.meta["torch_fn"] = (parent.name, str(parent.target))
        before = set(gm.graph.nodes)
        assert pass_type()(gm).modified
        children = set(gm.graph.nodes) - before
        assert children and parent not in gm.graph.nodes
        for child in children:
            if supply_handles:
                assert child.meta["debug_handle"] == handle
            else:
                assert "debug_handle" not in child.meta
            assert child.meta["stack_trace"] == parent.meta["stack_trace"]
            assert child.meta["source_fn_stack"][-2:] == [
                (parent.name, parent.target),
                (child.name, child.target),
            ]
            assert child.meta["torch_fn"] == parent.meta["torch_fn"]
            assert child.meta["nn_module_stack"] == parent.meta["nn_module_stack"]
            assert child.meta["nn_module_stack"] is not parent.meta["nn_module_stack"]
            if "from_node" in parent.meta:
                assert child.meta["from_node"] == parent.meta["from_node"]
                assert child.meta["from_node"] is not parent.meta["from_node"]
            assert "output_qparams" not in child.meta
        if pass_type is DecomposeMatmulPass:
            (bmm,) = (n for n in children if n.target == torch.ops.aten.bmm.default)
            assert bmm.meta["val"].shape == (6, 3, 5)
            assert bmm.meta["tensor_meta"].shape == (6, 3, 5)

    for n in gm.graph.nodes:
        if n.op == "placeholder" or n.target == torch.ops.aten.relu.default:
            assert n.meta["debug_handle"] == 90
    gm.graph.lint()
    torch.testing.assert_close(gm(*inputs), expected)


@pytest.mark.parametrize(
    "sdpa_pass",
    [DecomposeScaledDotProductAttentionPass, DecomposeSDPAWithRegularSoftmaxPass],
)
def test_sdpa_provenance_survives_a_second_decomposition(sdpa_pass):
    class DecomposeTranspose(GetDecompositionPass):
        targeted_ops = [torch.ops.aten.transpose.int]

    class Attention(torch.nn.Module):
        def forward(self, q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    inputs = tuple(torch.randn(1, 2, 3, 4) for _ in range(3))
    gm = torch.export.export(Attention(), inputs).module()
    (parent,) = (n for n in gm.graph.nodes if n.op == "call_function")
    parent.meta["debug_handle"] = 27
    parent.meta["stack_trace"] = "model attention traceback"
    expected = gm(*inputs)
    assert sdpa_pass()(gm).modified
    first_generation = set(gm.graph.nodes)
    transposes = {
        n.name for n in first_generation if n.target == torch.ops.aten.transpose.int
    }
    assert transposes
    assert DecomposeTranspose()(gm).modified
    grandchildren = set(gm.graph.nodes) - first_generation
    assert grandchildren
    for child in grandchildren:
        assert child.meta["debug_handle"] == 27
        assert child.meta["stack_trace"] == "model attention traceback"
        stack = child.meta["source_fn_stack"]
        assert (parent.name, parent.target) in stack
        assert any(
            name in transposes and target == torch.ops.aten.transpose.int
            for name, target in stack
        )
        assert stack[-1] == (child.name, child.target)
    torch.testing.assert_close(gm(*inputs), expected)

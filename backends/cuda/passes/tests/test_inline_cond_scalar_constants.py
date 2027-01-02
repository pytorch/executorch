# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
from pathlib import Path

import torch
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.passes.inline_cond_scalar_constants import (
    InlineCondScalarConstantsPass,
)
from executorch.exir import EdgeCompileConfig, to_edge, to_edge_transform_and_lower
from torch.export import export


class ScaledBranches(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cond(
            (x[:, 0] > 0.5).any(),
            lambda t: torch.where(t > 0.0, t * 2, 0.5),
            lambda t: t.argmax(-1, keepdim=True).float() + 3,
            (x,),
        )


def branch_constants(graph_module):
    return [
        node
        for module in graph_module.modules()
        if module is not graph_module and isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
        if node.op == "get_attr"
    ]


class TestInlineCondScalarConstantsPass(unittest.TestCase):
    def test_branch_constants_become_scalar_tensor_calls(self):
        x = torch.rand(4, 8)
        edge = to_edge(
            export(ScaledBranches(), (x,), strict=True),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        graph_module = edge.exported_program().graph_module
        self.assertTrue(branch_constants(graph_module))
        self.assertTrue(InlineCondScalarConstantsPass()(graph_module).modified)
        self.assertEqual(branch_constants(graph_module), [])
        for value in (x, x * 0.4):
            torch.testing.assert_close(
                edge.exported_program().module()(value), ScaledBranches()(value)
            )

    def test_shared_and_nested_constants(self):
        def branch_with(constant_users: int, child=None):
            module = torch.nn.Module()
            module.c = torch.tensor(1.5)
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            for _ in range(constant_users):
                x = graph.call_function(
                    torch.ops.aten.mul.Tensor, (x, graph.get_attr("c"))
                )
            if child is not None:
                module.child = child
                x = graph.call_module("child", (x,))
            graph.output(x)
            return torch.fx.GraphModule(module, graph)

        inner = branch_with(2)
        outer = branch_with(2, inner)
        root = torch.nn.Module()
        root.outer = outer
        graph = torch.fx.Graph()
        graph.output(graph.call_module("outer", (graph.placeholder("x"),)))
        graph_module = torch.fx.GraphModule(root, graph)
        x = torch.rand(3)
        expected = graph_module(x)
        self.assertTrue(InlineCondScalarConstantsPass()(graph_module).modified)
        self.assertEqual(branch_constants(graph_module), [])
        self.assertFalse(hasattr(outer, "c") or hasattr(inner, "c"))
        torch.testing.assert_close(graph_module(x), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    @unittest.skipIf(
        torch.version.hip is not None,
        "loads through the Python runtime, which the ROCm build does not include",
    )
    def test_cuda_backend_compiles_and_runs_both_branches(self):
        from executorch.runtime import Runtime

        x = torch.rand(4, 8)
        program = to_edge_transform_and_lower(
            export(ScaledBranches(), (x,), strict=True),
            partitioner=[
                CudaPartitioner(
                    [CudaBackend.generate_method_name_compile_spec("forward")]
                )
            ],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        ).to_executorch()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pte"
            path.write_bytes(program.buffer)
            program.write_tensor_data_to_file(temporary)
            method = Runtime.get().load_program(path).load_method("forward")
            for value in (x, x * 0.4):
                torch.testing.assert_close(
                    method.execute([value])[0].cpu(), ScaledBranches()(value)
                )

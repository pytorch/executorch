# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from contextlib import ExitStack
from unittest.mock import patch, PropertyMock

import torch
from executorch.exir.constant_inputs import ConstantInputs
from torch.export.graph_signature import InputKind


class ConstantInputsTest(unittest.TestCase):
    def setUp(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2))
                self.register_buffer("bias", torch.ones(2))
                self.register_buffer("scratch", torch.ones(2), persistent=False)
                self.register_buffer("cache", torch.zeros(2))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.cache.add_(x)
                return (
                    x * self.weight
                    + self.bias
                    + self.scratch
                    + self.cache
                    + torch.tensor([0.5, 0.25])
                )

        self.program = torch.export.export(
            Model(),
            (torch.ones(2),),
        ).run_decompositions()
        self.inputs = ConstantInputs.of(self.program)
        self.nodes = {node.name: node for node in self.program.graph.nodes}

    def test_classifies_lifted_inputs(self) -> None:
        for spec in self.program.graph_signature.input_specs:
            node = self.nodes[spec.arg.name]
            with self.subTest(kind=spec.kind, target=spec.target):
                self.assertEqual(
                    self.inputs.is_param_or_buffer(node),
                    spec.kind
                    in (
                        InputKind.PARAMETER,
                        InputKind.BUFFER,
                        InputKind.CONSTANT_TENSOR,
                    ),
                )
                self.assertEqual(
                    self.inputs.is_mutable_buffer(node),
                    spec.target == "cache",
                )
                self.assertEqual(
                    self.inputs.is_constant_buffer(node),
                    spec.kind == InputKind.BUFFER and spec.target != "cache",
                )
        self.assertTrue(self.inputs.lifted_tensor_constants)
        self.assertEqual(self.inputs.non_persistent_buffers, frozenset({"scratch"}))
        self.assertEqual(self.inputs.mutated_buffers, frozenset({"cache"}))

    def test_uses_placeholder_name_not_target(self) -> None:
        node = self.nodes[next(iter(self.inputs.buffers))]
        node.target = "not_a_signature_name"
        self.assertTrue(self.inputs.is_param_or_buffer(node))
        self.assertEqual(
            self.inputs.is_constant_buffer(node),
            self.inputs.buffers[node.name] != "cache",
        )

    def test_does_not_classify_get_attr_or_operators(self) -> None:
        graph = torch.fx.Graph()
        attr = graph.get_attr("weight")
        attr.name = next(iter(self.inputs.parameters))
        nodes = [attr] + [
            node for node in self.program.graph.nodes if node.op != "placeholder"
        ]
        for node in nodes:
            with self.subTest(op=node.op, name=node.name):
                self.assertFalse(self.inputs.is_param_or_buffer(node))
                self.assertFalse(self.inputs.is_mutable_buffer(node))
                self.assertFalse(self.inputs.is_constant_buffer(node))

    def test_reads_signature_mappings_once(self) -> None:
        signature = self.program.graph_signature
        properties = (
            "inputs_to_parameters",
            "inputs_to_buffers",
            "inputs_to_lifted_tensor_constants",
            "buffers_to_mutate",
            "non_persistent_buffers",
        )
        with ExitStack() as stack:
            mocks = []
            for name in properties:
                getter = getattr(type(signature), name).fget
                mocks.append(
                    stack.enter_context(
                        patch.object(
                            type(signature),
                            name,
                            new_callable=PropertyMock,
                            side_effect=lambda getter=getter: getter(signature),
                        )
                    )
                )
            inputs = ConstantInputs.of(self.program)
            for _ in range(3):
                for node in self.program.graph.nodes:
                    inputs.is_param_or_buffer(node)
                    inputs.is_mutable_buffer(node)
                    inputs.is_constant_buffer(node)
            for mock in mocks:
                mock.assert_called_once_with()

    def test_rebuild_after_signature_change(self) -> None:
        name = next(iter(self.inputs.parameters))
        self.program.graph_signature.input_specs = [
            spec
            for spec in self.program.graph_signature.input_specs
            if spec.arg.name != name
        ]
        self.assertTrue(self.inputs.is_param_or_buffer(self.nodes[name]))
        refreshed = ConstantInputs.of(self.program)
        self.assertFalse(refreshed.is_param_or_buffer(self.nodes[name]))

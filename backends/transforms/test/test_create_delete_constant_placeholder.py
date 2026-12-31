# Copyright 2025 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import logging

import pytest

import torch
from executorch.backends.transforms.utils import (
    create_constant_placeholder,
    delete_constant_placeholder,
)
from executorch.exir import to_edge
from executorch.exir.backend.canonical_partitioners.duplicate_constant_node_pass import (
    duplicate_constant_node,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import PassResult
from executorch.exir.pass_manager import ExportedProgramPassManager
from torch.export import export
from torch.export.graph_signature import InputKind


class EmptyNetwork(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    test_data: torch.Tensor = (torch.zeros(1),)


def _test_create_delete(kind: InputKind, persistent_buffer: bool = None):
    """
    Tests the utility functions create_constant_placeholder and delete_constant_placeholder
    """

    # Toy network with two nodes, input and output
    # The result should be 0 = 0
    module = EmptyNetwork()
    exported_program = export(module, args=module.test_data, strict=True)
    exported_program = to_edge(exported_program).exported_program()
    graph = exported_program.graph_module.graph
    assert len(graph.nodes) == 2
    assert exported_program.module()(torch.zeros(1)) == 0
    assert len(exported_program.graph_signature.input_specs) == 1
    assert len(exported_program.state_dict) == 0
    assert len(exported_program.constants) == 0

    const_name = "test_node"

    # Create one const node with value 1 and add it to the input
    input_node = list(graph.nodes)[0]
    with graph.inserting_before(input_node):
        const_node = create_constant_placeholder(
            exp_program=exported_program,
            graph=graph,
            kind=kind,
            name=const_name,
            data=torch.ones(1),
            persistent_buffer=persistent_buffer,
        )
    assert "val" in const_node.meta

    with graph.inserting_after(input_node):
        add_node = graph.create_node(
            "call_function",
            exir_ops.edge.aten.add.Tensor,
            args=(input_node, const_node),
            kwargs={},
        )

    output_node = graph.output_node()
    output_node.replace_input_with(input_node, add_node)

    # We should now have four nodes: test_node, input, add, output
    # The result should be 0 + 1 = 1
    assert exported_program.module()(torch.zeros(1)) == 1
    assert len(graph.nodes) == 4

    if kind == InputKind.PARAMETER:
        assert const_name in exported_program.graph_signature.inputs_to_parameters
        assert const_name in exported_program.state_dict
        assert len(exported_program.constants) == 0
    elif kind == InputKind.BUFFER and persistent_buffer:
        assert const_name in exported_program.graph_signature.inputs_to_buffers
        assert const_name in exported_program.state_dict
        assert len(exported_program.constants) == 0
    elif kind == InputKind.BUFFER and not persistent_buffer:
        assert const_name in exported_program.graph_signature.inputs_to_buffers
        assert len(exported_program.state_dict) == 0
        assert const_name in exported_program.constants
    elif kind == InputKind.CONSTANT_TENSOR:
        assert (
            const_name
            in exported_program.graph_signature.inputs_to_lifted_tensor_constants
        )
        assert len(exported_program.state_dict) == 0
        assert const_name in exported_program.constants
    else:
        raise RuntimeError("Wrong input kind")

    # Replacing the add op and using eliminate_dead_code() deletes the add op but not the input op
    output_node.replace_input_with(add_node, input_node)
    graph.eliminate_dead_code()
    assert len(graph.nodes) == 3

    # Delete the input op manually
    # The result should again be 0 = 0
    delete_constant_placeholder(exported_program, const_node)
    assert exported_program.module()(torch.zeros(1)) == 0
    assert len(graph.nodes) == 2
    assert len(exported_program.graph_signature.input_specs) == 1
    assert len(exported_program.state_dict) == 0
    assert len(exported_program.constants) == 0


def test_create_delete_sanitized_name():
    """
    torch.fx renames a placeholder whose requested name is not a valid
    identifier, e.g. '0_weight_fused_bn' from a top-level nn.Sequential.
    Target, graph signature and state_dict must follow the assigned name.
    """
    module = EmptyNetwork()
    exported_program = export(module, args=module.test_data, strict=True)
    exported_program = to_edge(exported_program).exported_program()
    graph = exported_program.graph_module.graph

    input_node = list(graph.nodes)[0]
    with graph.inserting_before(input_node):
        const_node = create_constant_placeholder(
            exp_program=exported_program,
            graph=graph,
            kind=InputKind.PARAMETER,
            name="0_test_node",
            data=torch.ones(1),
        )

    assert const_node.name != "0_test_node"
    assert const_node.name.isidentifier()
    assert const_node.target == const_node.name
    assert const_node.name in exported_program.graph_signature.inputs_to_parameters
    target = exported_program.graph_signature.inputs_to_parameters[const_node.name]
    assert target in exported_program.state_dict

    with graph.inserting_after(input_node):
        add_node = graph.create_node(
            "call_function",
            exir_ops.edge.aten.add.Tensor,
            args=(input_node, const_node),
            kwargs={},
        )
    output_node = graph.output_node()
    output_node.replace_input_with(input_node, add_node)

    # Recompiling emits the placeholder target as a function parameter name
    assert exported_program.module()(torch.zeros(1)) == 1

    output_node.replace_input_with(add_node, input_node)
    graph.eliminate_dead_code()
    delete_constant_placeholder(exported_program, const_node)
    assert len(exported_program.state_dict) == 0
    assert len(exported_program.graph_signature.input_specs) == 1


def test_create_same_name_returns_existing_node():
    """
    Requesting the same name twice must return the existing node instead of
    creating a duplicate, including when torch.fx renamed the placeholder.
    """
    # "block1-0_weight" mirrors torchvision regnet's hyphenated module names
    for requested_name in ("test_node", "0_test_node", "block1-0_weight"):
        module = EmptyNetwork()
        exported_program = export(module, args=module.test_data, strict=True)
        exported_program = to_edge(exported_program).exported_program()
        graph = exported_program.graph_module.graph

        input_node = list(graph.nodes)[0]
        with graph.inserting_before(input_node):
            first = create_constant_placeholder(
                exp_program=exported_program,
                graph=graph,
                kind=InputKind.PARAMETER,
                name=requested_name,
                data=torch.ones(1),
            )
        with graph.inserting_before(input_node):
            second = create_constant_placeholder(
                exp_program=exported_program,
                graph=graph,
                kind=InputKind.PARAMETER,
                name=requested_name,
                data=torch.ones(1),
            )

        assert first is second
        placeholders = [n for n in graph.nodes if n.op == "placeholder"]
        assert len(placeholders) == 2  # the created node and the user input
        assert len(exported_program.state_dict) == 1


def test_delete_placeholders_sharing_target():
    """
    duplicate_constant_node gives every copy the target of the original, so the
    tensor must stay until the last placeholder referring to it is deleted.
    """

    class SharedWeight(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return x + self.weight, x - self.weight

    exported_program = to_edge(
        export(SharedWeight(), (torch.zeros(1),), strict=True)
    ).exported_program()
    (weight_name,) = exported_program.graph_signature.inputs_to_parameters
    weight = next(n for n in exported_program.graph.nodes if n.name == weight_name)
    # A copy is made for a user in another delegate.
    for i, user in enumerate(weight.users):
        user.meta["delegation_tag"] = f"tag{i}"
    duplicate_constant_node(exported_program, weight_name)

    weight_nodes = [
        node
        for node in exported_program.graph.nodes
        if node.name in exported_program.graph_signature.inputs_to_parameters
    ]
    assert len(weight_nodes) == 2
    input_node = next(
        node
        for node in exported_program.graph.nodes
        if node.name in exported_program.graph_signature.user_inputs
    )
    for node in weight_nodes:
        node.replace_all_uses_with(input_node)

    delete_constant_placeholder(exported_program, weight_nodes[0])
    assert "weight" in exported_program.state_dict
    delete_constant_placeholder(exported_program, weight_nodes[1])
    assert len(exported_program.state_dict) == 0


def test_create_delete_parameter():
    _test_create_delete(InputKind.PARAMETER)


def test_create_delete_persistent_buffer():
    _test_create_delete(InputKind.BUFFER, True)


def test_create_delete_non_persistent_buffer():
    _test_create_delete(InputKind.BUFFER, False)


def test_create_delete_constant_tensor():
    _test_create_delete(InputKind.CONSTANT_TENSOR)


def _test_delete_inside_a_pass(kind: InputKind, persistent_buffer: bool = None):
    """Backend passes keep a reference to the program they were built from,
    while ExportedProgramPassManager runs them on a shallow copy of it. The
    deletion has to edit the shared signature in place, or the copy that the
    manager verifies and returns still lists the deleted placeholder."""
    module = EmptyNetwork()
    exported_program = export(module, args=module.test_data, strict=True)
    exported_program = to_edge(exported_program).exported_program()
    graph = exported_program.graph_module.graph

    const_name = "test_node"
    input_node = list(graph.nodes)[0]
    with graph.inserting_before(input_node):
        const_node = create_constant_placeholder(
            exp_program=exported_program,
            graph=graph,
            kind=kind,
            name=const_name,
            data=torch.ones(1),
            persistent_buffer=persistent_buffer,
        )
    assert len(exported_program.graph_signature.input_specs) == 2

    def delete_unused_constant(graph_module: torch.fx.GraphModule) -> PassResult:
        delete_constant_placeholder(exported_program, const_node)
        return PassResult(graph_module, True)

    result = ExportedProgramPassManager([delete_unused_constant])(exported_program)
    transformed = result.exported_program
    signature = transformed.graph_signature

    assert len(signature.input_specs) == 1
    assert const_name not in signature.inputs_to_parameters
    assert const_name not in signature.inputs_to_buffers
    assert const_name not in signature.inputs_to_lifted_tensor_constants
    assert len(transformed.state_dict) == 0
    assert len(transformed.constants) == 0
    assert transformed.module()(torch.zeros(1)) == 0


def test_delete_inside_a_pass_parameter():
    _test_delete_inside_a_pass(InputKind.PARAMETER)


def test_delete_inside_a_pass_persistent_buffer():
    _test_delete_inside_a_pass(InputKind.BUFFER, True)


def test_delete_inside_a_pass_non_persistent_buffer():
    _test_delete_inside_a_pass(InputKind.BUFFER, False)


def test_delete_inside_a_pass_constant_tensor():
    _test_delete_inside_a_pass(InputKind.CONSTANT_TENSOR)


class DeleteUnusedConstantPass:
    def __init__(self, exported_program, node: torch.fx.Node) -> None:
        self.exported_program = exported_program
        self.node = node

    def __call__(self, graph_module: torch.fx.GraphModule) -> PassResult:
        delete_constant_placeholder(self.exported_program, self.node)
        return PassResult(graph_module, True)


def test_delete_inside_a_pass_after_a_modifying_pass():
    module = EmptyNetwork()
    exported_program = to_edge(
        export(module, args=module.test_data, strict=True)
    ).exported_program()
    graph = exported_program.graph_module.graph
    input_node = next(n for n in graph.nodes if n.op == "placeholder")
    with graph.inserting_before(input_node):
        const_node = create_constant_placeholder(
            exp_program=exported_program,
            graph=graph,
            kind=InputKind.PARAMETER,
            name="const",
            data=torch.ones(1),
        )

    def modifying_pass(graph_module: torch.fx.GraphModule) -> PassResult:
        return PassResult(graph_module, True)

    delete_pass = DeleteUnusedConstantPass(exported_program, const_node)
    result = ExportedProgramPassManager([modifying_pass, delete_pass])(exported_program)
    transformed = result.exported_program

    assert delete_pass.exported_program is exported_program
    assert len(transformed.graph_signature.input_specs) == 1
    assert "const" not in transformed.graph_signature.inputs_to_parameters
    assert len(transformed.state_dict) == 0
    assert transformed.module()(torch.zeros(1)) == 0


class RecordProgramPass:
    def __init__(self, exported_program) -> None:
        self.exported_program = exported_program
        self.seen = []

    def __call__(self, graph_module: torch.fx.GraphModule) -> PassResult:
        self.seen.append(self.exported_program)
        return PassResult(graph_module, False)


def test_manager_rebinds_only_a_pass_holding_its_input_program():
    module = EmptyNetwork()
    exported_program = to_edge(
        export(module, args=module.test_data, strict=True)
    ).exported_program()
    other_program = copy.copy(exported_program)

    holds_none = RecordProgramPass(None)
    holds_other = RecordProgramPass(other_program)
    holds_input = RecordProgramPass(exported_program)
    result = ExportedProgramPassManager([holds_none, holds_other, holds_input])(
        exported_program
    )

    assert holds_none.seen == [None]
    assert holds_other.seen[0] is other_program
    assert holds_input.seen[0] is result.exported_program
    assert holds_input.exported_program is exported_program


class ReadOnlyProgramPass:
    def __init__(self, exported_program) -> None:
        self._exported_program = exported_program
        self.seen = []

    @property
    def exported_program(self):
        return self._exported_program

    def __call__(self, graph_module: torch.fx.GraphModule) -> PassResult:
        self.seen.append(self.exported_program)
        return PassResult(graph_module, False)


def test_manager_warns_about_a_read_only_program_attribute(caplog):
    module = EmptyNetwork()
    exported_program = to_edge(
        export(module, args=module.test_data, strict=True)
    ).exported_program()

    read_only = ReadOnlyProgramPass(exported_program)
    with caplog.at_level(logging.WARNING, logger="executorch.exir.pass_manager"):
        ExportedProgramPassManager([read_only])(exported_program)

    assert read_only.seen[0] is exported_program
    assert "ReadOnlyProgramPass" in caplog.text


class RaisingPass:
    def __init__(self, exported_program) -> None:
        self.exported_program = exported_program
        self.seen = []

    def __call__(self, graph_module: torch.fx.GraphModule) -> PassResult:
        self.seen.append(self.exported_program)
        raise RuntimeError("pass failed")


def test_manager_restores_the_program_when_a_pass_raises():
    module = EmptyNetwork()
    exported_program = to_edge(
        export(module, args=module.test_data, strict=True)
    ).exported_program()

    raising = RaisingPass(exported_program)
    with pytest.raises(Exception, match="'RaisingPass' pass"):
        ExportedProgramPassManager([raising])(exported_program)

    assert raising.seen[0] is not exported_program
    assert raising.exported_program is exported_program

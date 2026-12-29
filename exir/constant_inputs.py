# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from torch.export import ExportedProgram
from torch.fx import Node

EDGE_LIFTED_TENSOR_CONSTANT_META = "edge_lifted_tensor_constant"


@dataclass(frozen=True)
class ConstantInputs:
    """Graph-signature lookups for lifted tensor inputs.

    Construct once per traversal, and rebuild after changing the graph signature.
    ``ExportGraphSignature`` mapping properties rebuild their contents on each
    access. Classification uses placeholder names, not node targets; unlifted
    ``get_attr`` nodes are not constant inputs.

    Buffer mutation reflects the signature's write-back outputs. Callers working
    before functionalization must also account for in-place writes in the graph.
    """

    parameters: Mapping[str, str]
    buffers: Mapping[str, str]
    lifted_tensor_constants: Mapping[str, str]
    mutated_buffers: frozenset[str]
    non_persistent_buffers: frozenset[str]

    @staticmethod
    def of(program: ExportedProgram) -> ConstantInputs:
        signature = program.graph_signature
        return ConstantInputs(
            parameters=signature.inputs_to_parameters,
            buffers=signature.inputs_to_buffers,
            lifted_tensor_constants=signature.inputs_to_lifted_tensor_constants,
            mutated_buffers=frozenset(signature.buffers_to_mutate.values()),
            non_persistent_buffers=frozenset(signature.non_persistent_buffers),
        )

    def is_param_or_buffer(self, node: Node) -> bool:
        """Return whether a placeholder is a parameter, buffer or lifted tensor."""
        return node.op == "placeholder" and (
            node.name in self.parameters
            or node.name in self.buffers
            or node.name in self.lifted_tensor_constants
        )

    def is_mutable_buffer(self, node: Node) -> bool:
        """Return whether a buffer placeholder is written back by the program."""
        if node.op != "placeholder":
            return False
        target = self.buffers.get(node.name)
        return target is not None and target in self.mutated_buffers

    def is_constant_buffer(self, node: Node) -> bool:
        """Return whether a buffer placeholder has no signature write-back."""
        return (
            node.op == "placeholder"
            and node.name in self.buffers
            and not self.is_mutable_buffer(node)
        )

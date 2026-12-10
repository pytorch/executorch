# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable
from typing import cast, Protocol

from executorch.exir import ExportedProgram
from executorch.exir._program_utils import _get_updated_graph_signature
from executorch.exir.pass_base import (
    ExportedProgramPassBase,
    ExportedProgramPassResult,
    ExportPass,
)
from torch.fx import GraphModule
from torch.fx.passes.infra.pass_base import PassResult


class _ProgramOwningGraphPass(Protocol):
    exported_program: ExportedProgram


def graph_pass_name(graph_pass: Callable[[GraphModule], PassResult | None]) -> str:
    if isinstance(graph_pass, ExportPass):
        return type(graph_pass).__name__
    if hasattr(graph_pass, "__name__"):
        return graph_pass.__name__
    return type(graph_pass).__name__


class ExportedProgramGraphPassAdapter(ExportedProgramPassBase):
    """Run a graph pass against the pass manager's current ExportedProgram.

    Graph passes holding an exported program must create constants on the
    manager's shallow copy so graph and signature mutations stay together.
    """

    def __init__(self, graph_pass: Callable[[GraphModule], PassResult | None]) -> None:
        self.graph_pass = graph_pass
        self.__name__ = graph_pass_name(graph_pass)

    def call(self, exported_program: ExportedProgram) -> ExportedProgramPassResult:
        # Runtime protocol checks use static lookup and miss attributes
        # forwarded by graph-pass proxies.
        program_owner = (
            cast(_ProgramOwningGraphPass, self.graph_pass)
            if hasattr(self.graph_pass, "exported_program")
            else None
        )
        previous_program = (
            program_owner.exported_program if program_owner is not None else None
        )
        if program_owner is not None:
            program_owner.exported_program = exported_program
        try:
            result = self.graph_pass(exported_program.graph_module)
        finally:
            if program_owner is not None:
                program_owner.exported_program = cast(ExportedProgram, previous_program)

        if result is None:
            raise TypeError(
                f"The result of pass {graph_pass_name(self.graph_pass)} should be type PassResult."
            )
        if result.modified:
            result.graph_module.recompile()
            exported_program._graph_module = result.graph_module
            exported_program._graph_signature = _get_updated_graph_signature(
                exported_program.graph_signature,
                result.graph_module,
            )
        return ExportedProgramPassResult(exported_program, result.modified)

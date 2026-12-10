# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest

import torch

from executorch.backends.transforms.exported_program_graph_pass import (
    ExportedProgramGraphPassAdapter,
)
from executorch.exir.pass_manager import ExportedProgramPassManager, PassType
from torch.fx import GraphModule
from torch.fx.passes.infra.pass_base import PassResult


def test_exported_program_adapter_preserves_pass_names_in_errors() -> None:
    """Report wrapped pass names instead of the adapter class name."""

    def successful_pass(graph_module: GraphModule) -> PassResult:
        return PassResult(graph_module, False)

    def failing_pass(graph_module: GraphModule) -> PassResult:
        raise RuntimeError("test failure")

    exported_program = torch.export.export(torch.nn.ReLU(), (torch.randn(2, 3),))
    passes: list[PassType] = [
        ExportedProgramGraphPassAdapter(successful_pass),
        ExportedProgramGraphPassAdapter(failing_pass),
    ]

    with pytest.raises(Exception) as error:
        ExportedProgramPassManager(passes)(exported_program)

    assert "running the 'failing_pass' pass" in str(error.value)
    assert "following passes: ['successful_pass']" in str(error.value)


@pytest.mark.parametrize("should_raise", [False, True])
def test_exported_program_adapter_rebinds_a_forwarding_proxy(
    should_raise: bool,
) -> None:
    inputs = (torch.zeros(2, 3),)
    original = torch.export.export(torch.nn.ReLU(), inputs)
    active = torch.export.export(torch.nn.Sigmoid(), inputs)

    class StatefulPass:
        def __init__(self) -> None:
            self.exported_program = original

        def __call__(self, graph_module: GraphModule) -> PassResult:
            assert self.exported_program is active
            assert graph_module is active.graph_module
            if should_raise:
                raise RuntimeError("test failure")
            return PassResult(graph_module, False)

    class ForwardingProxy:
        graph_pass: StatefulPass

        def __init__(self, graph_pass: StatefulPass) -> None:
            object.__setattr__(self, "graph_pass", graph_pass)

        def __getattr__(self, name: str) -> object:
            return getattr(self.graph_pass, name)

        def __setattr__(self, name: str, value: object) -> None:
            setattr(self.graph_pass, name, value)

        def __call__(self, graph_module: GraphModule) -> PassResult:
            return self.graph_pass(graph_module)

    graph_pass = StatefulPass()
    adapter = ExportedProgramGraphPassAdapter(ForwardingProxy(graph_pass))
    if should_raise:
        with pytest.raises(RuntimeError, match="test failure"):
            adapter.call(active)
    else:
        assert adapter.call(active).exported_program is active
    assert graph_pass.exported_program is original

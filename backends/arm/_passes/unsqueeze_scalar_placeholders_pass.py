# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from typing import Set, Type

import torch
from executorch.backends.arm._passes import ArmPass
from executorch.exir import ExportedProgram
from executorch.exir.pass_base import ExportPass, PassResult
from torch._export.utils import is_buffer, is_param
from torch.export.graph_signature import InputKind

try:
    from torch._subclasses.fake_tensor import (  # type: ignore[attr-defined]
        get_fake_mode,
    )
except ImportError:  # TODO: delete once executorch requires torch 2.17
    from torch._subclasses.fake_tensor import FakeTensorMode, maybe_get_fake_mode

    def get_fake_mode(t: object) -> FakeTensorMode:
        mode = maybe_get_fake_mode(t)
        if mode is None:
            raise AttributeError(f"{type(t).__name__} is not a fake tensor")
        return mode


class UnsqueezeScalarPlaceholdersPass(ArmPass):
    """Placeholders that have node.meta["val"].shape = () cause issues later in
    the lowering.

    This pass unsqueezes the placeholders to make sure shape is at least (1,).

    """

    _passes_required_after: Set[Type[ExportPass]] = set()

    def __init__(self, exported_program: ExportedProgram, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.exported_program = exported_program

    def should_run_pass(self, graph_module: torch.fx.GraphModule) -> bool:
        for node in graph_module.graph.nodes:
            if node.op != "placeholder":
                continue
            if node.meta["val"].dim() != 0:
                continue
            if is_buffer(self.exported_program, node) or is_param(
                self.exported_program, node
            ):
                return True
        return False

    def call(self, graph_module: torch.fx.GraphModule):
        modified = False
        for node in graph_module.graph.nodes:
            if node.op != "placeholder":
                continue
            rank = node.meta["val"].dim()
            if rank == 0:
                if is_buffer(self.exported_program, node):
                    name = self.exported_program.graph_signature.inputs_to_buffers[
                        node.name
                    ]
                elif is_param(self.exported_program, node):
                    name = self.exported_program.graph_signature.inputs_to_parameters[
                        node.name
                    ]
                else:
                    continue

                tensor = self.exported_program.state_dict.get(name)

                # If we have a persistent=False buffer with no entry in state_dict
                spec = next(
                    s
                    for s in self.exported_program.graph_signature.input_specs
                    if getattr(s.arg, "name", None) == node.name
                )
                is_non_persistent_buffer = (
                    spec.kind is InputKind.BUFFER and spec.persistent is False
                )
                if tensor is None and is_non_persistent_buffer:
                    fake = node.meta["val"]
                    tensor = torch.ones_like(fake)

                # If we have a scalar, unsqueeze it
                if tensor.dim() == 0:
                    tensor = tensor.unsqueeze(0)

                # update or create entry in state_dict, recreate fake
                self.exported_program.state_dict[name] = tensor
                node.meta["val"] = get_fake_mode(node.meta["val"]).from_tensor(
                    tensor, static_shapes=True
                )
                modified = True

        if modified:
            graph_module = super().call(graph_module).graph_module
        return PassResult(graph_module, modified)

    def ensures(self, graph_module: torch.fx.GraphModule):
        for node in graph_module.graph.nodes:
            if node.op == "placeholder":
                rank = node.meta["val"].dim()
                if rank == 0:
                    if not (
                        is_buffer(self.exported_program, node)
                        or is_param(self.exported_program, node)
                    ):
                        continue
                    raise ValueError("Placeholders of rank 0 are not supported!")

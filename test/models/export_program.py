# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import argparse
import inspect
import os
import sys
from typing import Any, Dict, List, Type

import torch
from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge
from executorch.exir.capture._capture import patch_forward
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
from executorch.exir.program._program import ExecutorchProgramManager
from torch import nn
from torch.export import Dim, export

from ..end2end.exported_module import ExportedModule

"""Traces and exports nn.Modules to ExecuTorch .pte program files.

This tool mainly exists to export programs for C++ tests, but can also
be used to export models manually.
"""

#
# Module definitions.
#
# If we ever have more than a handful, consider splitting into multiple files.
#


class ModuleBasic(nn.Module):
    def __init__(self):
        super(ModuleBasic, self).__init__()

    def forward(self, x):
        return torch.sin(x).max()

    def get_random_inputs(self):
        return (torch.randn(100),)

    @staticmethod
    def get_export_kwargs() -> Dict[str, Any]:
        """Returns custom trace params for ExportedModule."""
        return {
            # aten::max.default does not have an out variant.
            "ignore_to_out_var_failure": True,
        }


class ModuleIndex(nn.Module):
    def __init__(self):
        super(ModuleIndex, self).__init__()

    def forward(self, x):
        # Weird index that happens to generate a None in torch.index.Tensor_out
        # which is desirable for deserialization testing. A modified form of
        # an example index from the PyTorch C++ tensor indexing notes.
        return x[1::2, torch.tensor([1, 2])]

    def get_random_inputs(self):
        return (torch.randn(10, 10, 10),)


# Used for testing int and bool inputs.
class ModuleIntBool(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: int, z: bool):
        return x + y + int(z)

    def get_random_inputs(self):
        return (torch.ones(1), 1, True)


class ModuleNoOp(nn.Module):
    def __init__(self):
        super(ModuleNoOp, self).__init__()

    def forward(self, x, y):
        return (x, y)

    def get_random_inputs(self):
        return (torch.randn(2, 2), torch.randn(2, 2))


class ModuleAdd(nn.Module):
    def __init__(self):
        super(ModuleAdd, self).__init__()

    def forward(self, x, y, alpha):
        return torch.add(x, y, alpha=alpha)

    def get_random_inputs(self):
        return (torch.randn(2, 2), torch.randn(2, 2), 1.0)


class ModuleAddHalf(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, alpha):
        return torch.add(x, y, alpha=alpha)

    def get_random_inputs(self):
        return (
            torch.randn(2, 2).half(),
            torch.randn(2, 2).half(),
            1.0,
        )


class ModuleChannelsLast(nn.Module):
    def forward(self, x):
        return x + x

    def get_random_inputs(self):
        return (torch.randn(1, 3, 4, 5).to(memory_format=torch.channels_last),)


class ModuleDynamicCatUnallocatedIO(nn.Module):
    def __init__(self):
        super(ModuleDynamicCatUnallocatedIO, self).__init__()
        # TODO(T163238401)
        self._inputs = (torch.randn(3, 4),)

    def forward(self, k):
        k = torch.cat((k, torch.ones(1, 4)))
        return k

    def get_random_inputs(self):
        return self._inputs

    def get_dynamic_shapes(self):
        return ({0: Dim("dim0_k", max=3)},)

    def get_memory_planning_pass(self):
        return MemoryPlanningPass(
            alloc_graph_input=False,
            alloc_graph_output=False,
        )

    @staticmethod
    def get_export_kwargs():
        return {}


class ModuleAddMul(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = 3 * torch.ones(2, 2, dtype=torch.float)
        self.b = 2 * torch.ones(2, 2, dtype=torch.float)

    def forward(self, x: torch.Tensor):
        out_1 = torch.mul(self.a, x)
        out_2 = torch.add(out_1, self.b)
        return out_2

    def get_random_inputs(self):
        return (torch.ones(2, 2, dtype=torch.float),)


# Used for program-data-separation.
class ModuleLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)

    def forward(self, x: torch.Tensor):
        return self.linear(x)

    def get_random_inputs(self):
        return (torch.randn(3),)


class ModuleMultipleEntry(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = 3 * torch.ones(2, 2, dtype=torch.float)
        self.b = 2 * torch.ones(2, 2, dtype=torch.float)

    def forward(self, x: torch.Tensor):
        return x + self.a

    def forward2(self, x: torch.Tensor):
        return x + self.a + self.b

    def get_random_inputs(self):
        return (torch.ones(2, 2, dtype=torch.float),)

    @staticmethod
    def get_method_names_to_export() -> List[str]:
        return ["forward", "forward2"]


class ModuleSimpleTrain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)
        self.loss = torch.nn.CrossEntropyLoss()

    def forward(self, x, y):
        return self.loss(self.linear(x).softmax(dim=0), y)

    def get_random_inputs(self):
        return (torch.randn(3), torch.tensor([1.0, 0.0, 0.0]))

    @staticmethod
    def export_joint():
        return True


class ModuleStateful(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("state", torch.zeros(1, dtype=torch.int32))

    def forward(self, x):
        self.state.add_(1)
        return x + self.state

    def get_random_inputs(self):
        return (torch.ones(1),)

    @staticmethod
    def export_state_names():
        return True


# Mimicking LLM with forward taking tokens and input_pos
class ModuleKVCacheInputPos(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)

    def forward(self, x, input_pos):
        return (self.linear(x.to(torch.float)).to(torch.long) + input_pos).to(
            torch.float
        )

    def get_random_inputs(self):
        return (
            torch.randint(100, [1, 3], dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
        )


# Mimicking LLM with forward taking tokens and cache_positions
class ModuleKVCacheCachePos(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)

    def forward(self, x, cache_positions):
        return (self.linear(x.to(torch.float)).to(torch.long) + cache_positions).to(
            torch.float
        )

    def get_random_inputs(self):
        return (
            torch.randint(100, [1, 3], dtype=torch.long),
            torch.arange(3, dtype=torch.long),
        )


# Mimicking LLM with forward taking only tokens
class ModuleNoKVCache(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)

    def forward(self, x):
        return self.linear(x.to(torch.float))

    def get_random_inputs(self):
        return (torch.randint(100, [1, 3], dtype=torch.long),)


class ModuleStaticNoKVCache(torch.nn.Module):
    def forward(self, tokens):
        values = tokens.to(torch.float)
        positions = torch.arange(4, dtype=torch.float, device=tokens.device).unsqueeze(
            0
        )
        padding_sum = values[:, 2:].sum()
        return torch.stack((values, positions + padding_sum), dim=-1)

    def get_random_inputs(self):
        return (torch.zeros(1, 4, dtype=torch.int32),)


class ModuleSharedState(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("state", torch.ones(1))

    def forward(self, x):
        return self.state.add_(1) + x

    def get_state(self):
        return self.state

    def set_state(self, x):
        self.state.copy_(x)

    # Including this is tech debt since we will immediately override it with the per method one.
    # ExportedModule is really old infra though from before multiple methods were supported. So
    # its really obnoxious to change.
    def get_random_inputs(self):
        return (torch.ones(1),)

    def get_random_inputs_per_method(self):
        return {
            "forward": (torch.ones(1),),
            "get_state": (),
            "set_state": (torch.ones(1),),
        }

    @staticmethod
    def get_method_names_to_export() -> List[str]:
        return ["forward", "get_state", "set_state"]

    @staticmethod
    def share_mutable_buffers():
        return True


class ModuleSharedStateInitialized(ModuleSharedState):
    """ModuleSharedState whose program stores the state's initial value."""

    def get_initialized_mutable_buffers(self) -> List[str]:
        return ["state"]


class ModuleSharedStateWithDevice(ModuleSharedStateInitialized):
    """ModuleSharedStateInitialized with its state planned in cuda:0 memory. Its
    ops run on the host and reach the state through copies across the device
    boundary."""

    def get_memory_planning_pass(self) -> MemoryPlanningPass:
        # Imported here so exporting other modules works with an installed
        # executorch that predates this pass.
        from executorch.exir.backend.test.device_util import BuffersOnDevicePlanningPass

        return BuffersOnDevicePlanningPass({"state"}, share_mutable_buffers=True)


class _SharingPassWithoutMarker(MemoryPlanningPass):
    """Shares mutable buffers like an exporter that does not mark them."""

    def run_multimethod(self) -> None:
        graph_modules = self.state.graph_modules
        super().run_multimethod()
        for graph_module in graph_modules:
            graph_module.meta.pop("shared_non_const_buffers", None)


class ModuleSharedStateUnmarked(ModuleSharedState):
    """ModuleSharedState in a program that does not mark its shared state."""

    def get_memory_planning_pass(self) -> MemoryPlanningPass:
        return _SharingPassWithoutMarker(share_mutable_buffers=True)


class ModuleSharedStateTwoBuffers(torch.nn.Module):
    """2 shared buffers, each changed by only one method, which alone stores its
    initial value, and read by a third method that stores neither."""

    def __init__(self):
        super().__init__()
        self.register_buffer("first", torch.ones(1))
        self.register_buffer("second", torch.full((1,), 10.0))

    def forward(self, x):
        return self.first.add_(1) + x

    def bump_second(self, x):
        return self.second.add_(1) + x

    def both(self, x):
        return self.first + self.second + x

    @staticmethod
    def export_to_executorch() -> ExecutorchProgramManager:
        model, methods = ModuleSharedStateTwoBuffers(), {}
        for name in ("both", "forward", "bump_second"):
            with patch_forward(model, getattr(model, name)):
                methods[name] = export(model, (torch.zeros(1),))
        return (
            to_edge(methods, compile_config=EdgeCompileConfig(_check_ir_validity=False))
            .transform(
                {
                    "forward": [InitializedMutableBufferPass(["first"])],
                    "bump_second": [InitializedMutableBufferPass(["second"])],
                }
            )
            .to_executorch(
                ExecutorchBackendConfig(
                    memory_planning_pass=MemoryPlanningPass(share_mutable_buffers=True)
                )
            )
        )


#
# Main logic.
#


def export_module_to_program(
    module_class: Type[nn.Module],
    external_constants: bool = False,
) -> ExecutorchProgramManager:
    """Exports the module and returns the serialized program data."""
    torch.manual_seed(0)
    if hasattr(module_class, "export_to_executorch"):
        if external_constants:
            raise ValueError(
                f"{module_class.__name__} exports itself, without external constants"
            )
        # pyre-ignore[16]: pyre doesn't know about export_to_executorch.
        return module_class.export_to_executorch()
    # Look for an optional @staticmethod that defines custom trace params.
    export_kwargs: Dict[str, Any] = {}
    if hasattr(module_class, "get_export_kwargs"):
        # pyre-ignore[16]: pyre doesn't know about get_export_kwargs.
        export_kwargs = module_class.get_export_kwargs()
    export_joint = False
    export_state_names = False
    share_mutable_buffers = False
    if hasattr(module_class, "export_joint"):
        # pyre-ignore[16]: pyre just cant figure it out
        export_joint = module_class.export_joint()
    if hasattr(module_class, "export_state_names"):
        # pyre-ignore[16]: pyre just cant figure it out
        export_state_names = module_class.export_state_names()
    if hasattr(module_class, "get_method_names_to_export"):
        # pyre-ignore[16]: pyre just cant figure it out
        methods = module_class.get_method_names_to_export()
    else:
        methods = ["forward"]
    if hasattr(module_class, "share_mutable_buffers"):
        # pyre-ignore[16]: pyre just cant figure it out
        share_mutable_buffers = module_class.share_mutable_buffers()
    module = ExportedModule.export(
        module_class,
        methods,
        export_joint_graph=export_joint,
        external_constants=external_constants,
        export_state_names=export_state_names,
        share_mutable_buffers=share_mutable_buffers,
        **export_kwargs,
    )
    return module.executorch_program


def main() -> None:
    # These args are optimized for genrule usage. There's a lot of startup
    # overhead for this tool, so it's faster to export multiple models at once
    # when possible.
    torch.manual_seed(0)
    parser = argparse.ArgumentParser(
        prog="export_program",
        description="Exports nn.Module models to ExecuTorch .pte files",
    )
    parser.add_argument(
        "--modules",
        help="Comma-separated list of model class names to export; "
        + "e.g., '--modules=ModuleBasic,ModuleAdd'",
        type=lambda s: [item.strip() for item in s.split(",")],
    )
    parser.add_argument(
        "--outdir",
        type=str,
        required=True,
        help="Path to the directory to write <classname>.pte files and .ptd files to",
    )
    parser.add_argument(
        "--external-constants",
        action="store_true",
        help="Export the model with external constants",
    )
    args = parser.parse_args()

    # Find the classes to export. Only looks in this module for now, but could
    # be extended to look in other modules if helpful.
    module_names_to_classes: Dict[str, Type[nn.Module]] = {}
    for module in args.modules:
        module_class = getattr(sys.modules[__name__], module, None)
        if not (inspect.isclass(module_class) and issubclass(module_class, nn.Module)):
            raise NameError(f"Could not find nn.Module class named '{module}'")
        module_names_to_classes[module] = module_class

    # Export and write to the output files.
    os.makedirs(args.outdir, exist_ok=True)
    for module_name, module_class in module_names_to_classes.items():
        if args.external_constants:
            module_name = f"{module_name}Program"
        outfile = os.path.join(args.outdir, f"{module_name}.pte")
        prog = export_module_to_program(
            module_class,
            external_constants=args.external_constants,
        )
        with open(outfile, "wb") as fp:
            prog.write_to_file(fp)
            print(f"Exported {module_name} and wrote program data to {outfile}")

        if args.external_constants:
            # current infra doesnt easily allow renaming this file, so just hackily do it here.
            prog._tensor_data[f"{module_name}"] = prog._tensor_data.pop(
                "_default_external_constant"
            )
        prog.write_tensor_data_to_file(args.outdir)


if __name__ == "__main__":
    main()

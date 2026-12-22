# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Export the VGF/Vulkan placement example and inspect its execution plan."""

import argparse
import json
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as F
from executorch.backends.arm.vgf import VgfCompileSpec
from executorch.backends.arm.vgf.partitioner import VgfPartitioner
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from executorch.exir._serialize._program import deserialize_pte_binary
from executorch.exir.backend.utils import format_delegated_graph
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.schema import DelegateCall, KernelCall, Program
from torch.fx.passes.operator_support import OperatorSupportBase

EXPECTED_SEQUENCE = ["VgfBackend", "VulkanBackend", "VgfBackend"]


class MixedModel(torch.nn.Module):
    def __init__(self, vulkan_first: bool = False) -> None:
        super().__init__()
        self.vulkan_first = vulkan_first

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.vulkan_first:
            x = torch.sigmoid(x)  # Vulkan prefix for the initialization regression.
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
        else:
            x = F.avg_pool2d(x, kernel_size=2, stride=2)  # VGF prefix
            x = torch.sigmoid(x)  # Deliberate placement, not a support claim.
        return x * x + 0.25  # VGF suffix


class KeepSigmoidForVulkan(OperatorSupportBase):
    """Placement policy for this test only; do not change backend support tables."""

    def is_node_supported(
        self, submodules: Mapping[str, torch.nn.Module], node: torch.fx.Node
    ) -> bool:
        del submodules
        return node.target not in {
            torch.ops.aten.sigmoid.default,
            exir_ops.edge.aten.sigmoid.default,
        }


def assert_execution_plan(
    program: Program, expected_sequence: list[str] | None
) -> tuple[list[str], list[str]]:
    plans = [p for p in program.execution_plan if p.name == "forward"]
    if len(plans) != 1:
        raise RuntimeError(f"Expected one forward execution plan, got {len(plans)}")
    plan = plans[0]
    if len(plan.chains) != 1:
        raise RuntimeError("This linear example must emit exactly one execution chain")
    sequence: list[str] = []
    fallback: list[str] = []
    for instruction in plan.chains[0].instructions:
        args = instruction.instr_args
        if isinstance(args, DelegateCall):
            sequence.append(plan.delegates[args.delegate_index].id)
        elif isinstance(args, KernelCall):
            operator = plan.operators[args.op_index]
            fallback.append(f"{operator.name}.{operator.overload}")
    if fallback or not sequence:
        raise RuntimeError(
            f"Expected full delegation. Delegates={sequence}, CPU kernels={fallback}"
        )
    if expected_sequence is not None and sequence != expected_sequence:
        raise RuntimeError(
            f"Mixed placement changed. Expected {expected_sequence}, got {sequence}"
        )
    return sequence, fallback


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("vgf_vulkan_shared_out")
    )
    parser.add_argument("--compiler-flag", action="append", default=[])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--vulkan-first", action="store_true")
    modes.add_argument(
        "--default-placement",
        action="store_true",
        help="Use VGF-first partitioning without reserving sigmoid for Vulkan.",
    )
    args = parser.parse_args()
    torch.manual_seed(0)
    model = MixedModel(vulkan_first=args.vulkan_first).eval()
    x = torch.linspace(-2.0, 2.0, 1 * 3 * 8 * 8, dtype=torch.float32).reshape(
        1, 3, 8, 8
    )
    with torch.no_grad():
        expected = model(x).contiguous()
        exported = torch.export.export(model, (x,), strict=True)
    spec = VgfCompileSpec(tosa_spec="TOSA-1.0+FP", compiler_flags=args.compiler_flag)
    spec.validate_environment()
    checks = [] if args.default_placement else [KeepSigmoidForVulkan()]
    edge = to_edge_transform_and_lower(
        exported,
        partitioner=[
            VgfPartitioner(spec, additional_checks=checks),
            VulkanPartitioner(),
        ],
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, _skip_dim_order=True
        ),
    )
    edge_graph = format_delegated_graph(edge.exported_program().graph_module)
    pte_bytes = edge.to_executorch().buffer
    expected_sequence = None
    if not args.default_placement:
        expected_sequence = (
            ["VulkanBackend", "VgfBackend"] if args.vulkan_first else EXPECTED_SEQUENCE
        )
    sequence, cpu_kernels = assert_execution_plan(
        deserialize_pte_binary(pte_bytes).program, expected_sequence
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pte = args.output_dir / "vgf_vulkan_vgf.pte"
    pte.write_bytes(pte_bytes)
    x.numpy().astype("<f4").tofile(args.output_dir / "input0.bin")
    expected.numpy().astype("<f4").tofile(args.output_dir / "expected0.bin")
    (args.output_dir / "edge_graph.txt").write_text(edge_graph, encoding="utf-8")
    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model": pte.name,
                "input_shape": list(x.shape),
                "output_shape": list(expected.shape),
                "dtype": "float32-little-endian",
                "delegate_call_order": sequence,
                "cpu_kernel_calls": cpu_kernels,
                "rtol": 1e-4,
                "atol": 1e-5,
                "placement": (
                    "default VGF-first partitioning"
                    if args.default_placement
                    else "sigmoid explicitly excluded from VGF for this example"
                ),
                "runtime_options_serialized": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(" -> ".join(sequence))
    print(f"Wrote {pte}")


if __name__ == "__main__":
    main()

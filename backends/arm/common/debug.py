# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

import tosa_serializer as ts
from executorch.exir.backend.backend_details import PreprocessResult
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.print_program import inspect_node
from torch.export.exported_program import ExportedProgram

logger = logging.getLogger(__name__)


def debug_node(node: torch.fx.Node, graph_module: torch.fx.GraphModule):
    # Debug output of node information
    logger.info(get_node_debug_info(node, graph_module))


def get_node_debug_info(
    node: torch.fx.Node, graph_module: torch.fx.GraphModule | None = None
) -> str:
    output = (
        f"  {inspect_node(graph=graph_module.graph, node=node)}\n"
        if graph_module
        else ""
        "-- NODE DEBUG INFO --\n"
        f"  Op is {node.op}\n"
        f"  Name is {node.name}\n"
        f"  Node target is {node.target}\n"
        f"  Node args is {node.args}\n"
        f"  Node kwargs is {node.kwargs}\n"
        f"  Node users is {node.users}\n"
        "  Node.meta = \n"
    )
    for k, v in node.meta.items():
        if k == "stack_trace":
            matches = v.split("\n")
            output += "      'stack_trace =\n"
            for m in matches:
                output += f"      {m}\n"
        else:
            output += f"    '{k}' = {v}\n"

            if isinstance(v, list):
                for i in v:
                    output += f"      {i}\n"
    return output


# Only needed for the legacy API, which preprocesses one delegate at a time.
MULTIPLE_TOSA_OUTPUTS = "arm_multiple_tosa_outputs"


@dataclass(frozen=True)
class TosaDebugArtifact:
    """Naming information for one TOSA dump in an Arm preprocessing batch."""

    single: bool
    method_name: str | None = None
    index: int | None = None


def preprocess_arm_multimethod(
    preprocess: Callable[
        [ExportedProgram, list[CompileSpec], TosaDebugArtifact], PreprocessResult
    ],
    edge_programs: dict[str, list[ExportedProgram]],
    compile_specs: dict[str, list[list[CompileSpec]]],
) -> dict[str, list[PreprocessResult]]:
    """Keep method and partition identity local to this Arm lowering batch."""
    single = sum(map(len, edge_programs.values())) == 1
    results = {}
    for method, programs in edge_programs.items():
        assert method in compile_specs, f"Missing compile specs for {method}"
        specs = compile_specs[method]
        assert len(programs) == len(specs), f"Compile spec count mismatch for {method}"
        results[method] = [
            preprocess(
                program,
                spec,
                TosaDebugArtifact(single=single, method_name=method, index=index),
            )
            for index, (program, spec) in enumerate(zip(programs, specs))
        ]
    return results


def _artifact_component(name: str) -> str:
    # Encoding uppercase bytes also keeps method names distinct on case-insensitive filesystems.
    return "".join(
        chr(b) if b in b"abcdefghijklmnopqrstuvwxyz0123456789_-" else f"%{b:02X}"
        for b in name.encode("utf-8")
    )


def dump_tosa_debug_json(
    binary: bytes,
    path: str,
    tag: str,
    tosa_spec: str,
    events: str,
    artifact: TosaDebugArtifact,
) -> None:
    """Pair the event list with its TOSA file.

    Retain debug.json for a single partition.

    """
    tag_prefix = f"{_artifact_component(tag)}_" if tag else ""
    if not tag and not artifact.single and artifact.index is not None:
        tag_prefix = f"partition.{artifact.index}_"
    # The default method keeps its existing flatbuffer name.
    prefix = (
        "_"
        if artifact.method_name is None or artifact.method_name == "forward"
        else f".{_artifact_component(artifact.method_name)}."
    )
    binary_path = debug_tosa_dump(binary, path, f"{prefix}{tag_prefix}{tosa_spec}")
    binary_path.with_suffix(".debug.json").write_text(events, encoding="utf-8")
    legacy = binary_path.with_name("debug.json")
    if artifact.single:
        legacy.write_text(events, encoding="utf-8")
    else:
        # A previous single-partition export may have used this directory.
        legacy.unlink(missing_ok=True)


# Output TOSA flatbuffer for debugging
def debug_tosa_dump(tosa_graph: bytes, path: str, suffix: str = "") -> Path:
    filename = f"output{suffix}.tosa"

    logger.info(f"Emitting debug output to: {path=}, {suffix=}")

    os.makedirs(path, exist_ok=True)

    filepath_tosa_fb = os.path.join(path, filename)
    with open(filepath_tosa_fb, "wb") as f:
        f.write(tosa_graph)
    if not os.path.exists(filepath_tosa_fb):
        raise IOError("Failed to write TOSA flatbuffer")
    return Path(filepath_tosa_fb)


def debug_fail(
    node,
    graph_module,
    tosa_graph: Optional[ts.TosaSerializer] = None,
    path: Optional[str] = None,
):
    logger.warning("Internal error due to poorly handled node:")
    if tosa_graph is not None and path:
        debug_tosa_dump(tosa_graph.serialize(), path)
        logger.warning(f"Debug output captured in '{path}'.")
    debug_node(node, graph_module)

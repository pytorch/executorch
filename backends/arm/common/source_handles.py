# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Source Edge handles carried by operations during Arm lowering."""

from executorch.exir.debug_handle_utils import (
    DEBUG_HANDLE_KEY,
    merge_source_handles,
    SOURCE_HANDLES,
    UNSET_DEBUG_HANDLE,
)
from executorch.exir.graph_module import get_cond_while_submodules
from torch.fx import GraphModule

__all__ = [
    "annotate_partition",
    "decode_source_handles",
    "merge_source_handles",
    "SOURCE_HANDLES",
    "SOURCE_VERSION",
    "SOURCE_VERSION_KEY",
]

# Model Converter must preserve the versioned TOSA location
# JSON verbatim as the NonSemantic.Graph.DebugInfo.1 DebugOperation Name.
SOURCE_VERSION_KEY = "executorch_edge_debug_handles_version"
SOURCE_VERSION = 1


def annotate_partition(graph_module: GraphModule) -> bool:
    """Seed Edge operations and report whether any have valid origins."""
    seeded = False
    for node in graph_module.graph.nodes:
        handle = node.meta.get(DEBUG_HANDLE_KEY)
        if (
            node.op == "call_function"
            and type(handle) is int
            and handle > UNSET_DEBUG_HANDLE
        ):
            node.meta[SOURCE_HANDLES] = (handle,)
            seeded = True
    # Match TOSABackend's recursive lowering, including while_loop bodies.
    for _, submodule, _ in get_cond_while_submodules(graph_module):
        if annotate_partition(submodule):
            seeded = True
    return seeded


def decode_source_handles(handles: object) -> tuple[int, ...]:
    """Validate positive integer handles and return sorted unique origins."""
    if not isinstance(handles, list) or any(
        type(h) is not int or h <= UNSET_DEBUG_HANDLE for h in handles
    ):
        raise ValueError("Invalid source Edge handles in VGF debug record")
    return tuple(sorted(set(handles)))

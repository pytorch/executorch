# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Source Edge handles carried by operations during Arm lowering."""

from torch.fx import GraphModule, Node

SOURCE_HANDLES = "executorch_edge_debug_handles"


def annotate_partition(graph_module: GraphModule) -> None:
    # Seed only source call_function nodes. Constants and compiler-created
    # helpers without a known source must never acquire a guessed handle.
    for node in graph_module.graph.nodes:
        handle = node.meta.get("debug_handle")
        if node.op == "call_function" and type(handle) is int and handle >= 0:
            node.meta[SOURCE_HANDLES] = (handle,)


def merge_source_handles(result: Node, *contributors: Node) -> None:
    handles = set(result.meta.get(SOURCE_HANDLES, ()))
    for node in contributors:
        handles.update(node.meta.get(SOURCE_HANDLES, ()))
    if handles:
        result.meta[SOURCE_HANDLES] = tuple(sorted(handles))

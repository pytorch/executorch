# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import NamedTuple, Optional

import torch
from executorch.backends.transforms.permute_pass_utils import get_arg, set_arg
from executorch.backends.transforms.utils import (
    add_constant,
    delete_constant_placeholder,
    get_constant,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind
from torch.fx import Node

_SCATTERS = (exir_ops.edge.aten.scatter.src, exir_ops.edge.aten.index_put.default)


class _Write(NamedTuple):
    """A scatter that overwrites whole slices of its input along ``dim``, at the
    unique constant ``indices``; ``src`` holds those slices in order."""

    dim: int
    indices: list[int]
    src: Node


def _single_index(
    ep: ExportedProgram, indices: list[Optional[Node]]
) -> Optional[tuple[int, torch.Tensor]]:
    """The position and value of the only index in an ``index`` or ``index_put``
    indices list, if it is a 1-D constant."""
    present = [(i, index) for i, index in enumerate(indices) if index is not None]
    if len(present) != 1:
        return None
    position, index_node = present[0]
    index = get_constant(ep, index_node)
    # A bool or uint8 index is a mask, not positions.
    if (
        index is None
        or index.dim() != 1
        or index.dtype not in (torch.int32, torch.int64)
    ):
        return None
    return position, index


def _write(ep: ExportedProgram, node: Node) -> Optional[_Write]:
    if node.target not in _SCATTERS:
        return None
    shape = node.meta["val"].shape
    if not shape:
        return None
    if node.target == exir_ops.edge.aten.index_put.default:
        found = _single_index(ep, get_arg(node, "indices", list))
        if found is None or get_arg(node, "accumulate", bool):
            return None
        dim, index = found
        src = get_arg(node, "values", Node)
    else:
        dim = get_arg(node, "dim", int) % len(shape)
        constant = get_constant(ep, get_arg(node, "index", Node))
        if (
            constant is None
            or constant.numel() == 0
            or any(constant.shape[d] != shape[d] for d in range(len(shape)) if d != dim)
        ):
            return None
        # One index row along dim, broadcast over the other dims.
        rows = constant.movedim(dim, -1).reshape(-1, constant.shape[dim])
        if not torch.equal(rows, rows[:1].expand_as(rows)):
            return None
        index = rows[0]
        src = get_arg(node, "src", Node)
    if tuple(src.meta["val"].shape) != (*shape[:dim], len(index), *shape[dim + 1 :]):
        return None
    indices = (index % shape[dim]).tolist()
    if len(set(indices)) != len(indices):
        return None
    return _Write(dim, indices, src)


def _index_nodes(node: Node) -> list[Node]:
    if node.target == exir_ops.edge.aten.scatter.src:
        return [get_arg(node, "index", Node)]
    return [index for index in get_arg(node, "indices", list) if index is not None]


class RemoveRedundantScatterGatherPass(ExportedProgramPassBase):
    """Removes scatters and gathers that only move data between constant indices.

    A gather (``index.Tensor`` with one constant index along a dim) of a scatter
    that overwrote whole slices along that dim at unique constant indices reads
    only the scattered slices when its indices are a subset of the scatter's,
    and only the scatter's input when they are disjoint: it then gathers from
    the scattered values (or is replaced by them, if it reads them all in order)
    or from the scatter's input. A scatter whose result only feeds another
    scatter that overwrites a superset of its indices is skipped. The scatters
    are ``scatter.src`` and non-accumulating ``index_put``, with one index tensor
    along one dim, broadcast over the other dims.
    """

    def call(self, exported_program: ExportedProgram) -> ExportedProgramPassResult:
        graph = exported_program.graph
        modified = False
        # Index inputs of rewritten nodes, deleted below if left unused.
        replaced: list[Node] = []
        for gather in graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.index.Tensor
        ):
            indices = get_arg(gather, "indices", list)
            found = _single_index(exported_program, indices)
            scatter = get_arg(gather, "input", Node)
            write = _write(exported_program, scatter)
            if found is None or write is None or found[0] != write.dim:
                continue
            dim, index = found
            replaced += _index_nodes(gather) + _index_nodes(scatter)
            gathered = (index % scatter.meta["val"].shape[dim]).tolist()
            if gathered == write.indices:
                gather.replace_all_uses_with(write.src)
                graph.erase_node(gather)
            elif set(gathered).isdisjoint(write.indices):
                set_arg(gather, "input", get_arg(scatter, "input", Node))
            elif set(gathered) <= set(write.indices):
                positions = add_constant(
                    exported_program,
                    f"{gather.name}_positions",
                    torch.tensor(
                        [write.indices.index(i) for i in gathered], dtype=index.dtype
                    ),
                    gather,
                    InputKind.CONSTANT_TENSOR,
                )
                set_arg(
                    gather,
                    "indices",
                    [positions if i == dim else None for i in range(len(indices))],
                )
                set_arg(gather, "input", write.src)
            else:
                continue
            modified = True
        for target in _SCATTERS:
            for scatter in graph.find_nodes(op="call_function", target=target):
                inner = get_arg(scatter, "input", Node)
                outer_write = _write(exported_program, scatter)
                inner_write = _write(exported_program, inner)
                if (
                    outer_write is None
                    or inner_write is None
                    or len(inner.users) != 1
                    or inner_write.dim != outer_write.dim
                    or not set(inner_write.indices) <= set(outer_write.indices)
                ):
                    continue
                # Only the input: the outer scatter may also take the inner one
                # as src.
                set_arg(scatter, "input", get_arg(inner, "input", Node))
                replaced += _index_nodes(inner)
                modified = True
        if modified:
            graph.eliminate_dead_code()
            for node in dict.fromkeys(replaced):
                if not node.users and get_constant(exported_program, node) is not None:
                    delete_constant_placeholder(exported_program, node)
            exported_program.graph_module.recompile()
        return ExportedProgramPassResult(exported_program, modified)

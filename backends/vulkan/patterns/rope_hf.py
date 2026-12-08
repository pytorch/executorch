# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator
import sys

from functools import lru_cache
from typing import List, Optional, TypeGuard

import torch

from executorch.backends.vulkan.patterns.pattern_registry import (
    PatternMatch,
    register_pattern_detector,
    register_pattern_graph,
    register_pattern_replacement,
)

from executorch.exir import EdgeCompileConfig, ExportedProgram, to_edge
from executorch.exir.dialects._ops import ops as exir_ops

from torch.export import export
from torch.fx import Node
from torch.fx.experimental.symbolic_shapes import statically_known_true


class HfRotaryEmbeddingPattern(torch.nn.Module):
    """
    HuggingFace-style RoPE using rotate_half convention.
    Matches the hf_apply_rotary_emb function in examples/models/llama/rope.py.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ):
        cos = freqs_cos.unsqueeze(1)
        sin = freqs_sin.unsqueeze(1)

        rotary_dim = cos.shape[-1]
        q_rot, q_pass = xq[..., :rotary_dim], xq[..., rotary_dim:]
        k_rot, k_pass = xk[..., :rotary_dim], xk[..., rotary_dim:]

        q_embed = torch.cat(
            [(q_rot.float() * cos) + (self._rotate_half(q_rot.float()) * sin), q_pass],
            dim=-1,
        )
        k_embed = torch.cat(
            [(k_rot.float() * cos) + (self._rotate_half(k_rot.float()) * sin), k_pass],
            dim=-1,
        )
        return q_embed.type_as(xq), k_embed.type_as(xk)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)


@lru_cache(maxsize=2)
@register_pattern_graph("hf_rope")
def get_hf_rope_graphs() -> List[torch.fx.GraphModule]:
    batch_size = 1
    seq_len = 1
    n_heads = 4
    n_kv_heads = 2
    head_dim = 32

    graphs = []
    dtype = torch.float32

    # Full rotation pattern (partial_rotary_factor == 1.0): freqs_dim == head_dim
    xq = torch.randn(batch_size, seq_len, n_heads, head_dim, dtype=dtype)
    xk = torch.randn(batch_size, seq_len, n_kv_heads, head_dim, dtype=dtype)
    freqs_cos = torch.randn(seq_len, head_dim, dtype=dtype)
    freqs_sin = torch.randn(seq_len, head_dim, dtype=dtype)

    edge = to_edge(
        export(
            HfRotaryEmbeddingPattern(),
            (xq, xk, freqs_cos, freqs_sin),
            strict=True,
        ),
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    gm = edge.exported_program().graph_module
    graphs.append(gm)

    # Partial rotation pattern (partial_rotary_factor < 1.0): freqs_dim < head_dim
    # e.g. head_dim=32, rotary_dim=24 (0.75 factor), so q_pass is non-empty
    rotary_dim = 24
    xq_partial = torch.randn(batch_size, seq_len, n_heads, head_dim, dtype=dtype)
    xk_partial = torch.randn(batch_size, seq_len, n_kv_heads, head_dim, dtype=dtype)
    freqs_cos_partial = torch.randn(seq_len, rotary_dim, dtype=dtype)
    freqs_sin_partial = torch.randn(seq_len, rotary_dim, dtype=dtype)

    edge_partial = to_edge(
        export(
            HfRotaryEmbeddingPattern(),
            (xq_partial, xk_partial, freqs_cos_partial, freqs_sin_partial),
            strict=True,
        ),
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    gm_partial = edge_partial.exported_program().graph_module
    graphs.append(gm_partial)

    return graphs


def identify_hf_rotary_emb_io_nodes(
    ep: ExportedProgram,
    graph_module: torch.fx.GraphModule,
    match: PatternMatch,
) -> Optional[List[torch.fx.Node]]:
    input_nodes = match.input_nodes
    if len(input_nodes) != 4:
        return None

    xq, xk, freqs_cos, freqs_sin = input_nodes

    output_nodes = match.output_nodes
    if len(output_nodes) != 2:
        return None

    xq_out, xk_out = output_nodes

    return [xq, xk, freqs_cos, freqs_sin, xq_out, xk_out]


@register_pattern_replacement("hf_rope")
def create_hf_rotary_emb_custom_op(
    ep: ExportedProgram,
    graph_module: torch.fx.GraphModule,
    match: PatternMatch,
):
    io_nodes = identify_hf_rotary_emb_io_nodes(ep, graph_module, match)
    if io_nodes is None:
        return

    assert len(io_nodes) == 6
    xq, xk, freqs_cos, freqs_sin, xq_out, xk_out = io_nodes

    # Check if freqs come from slice_copy and extract full table + start_pos
    if (
        freqs_cos.op == "call_function"
        and freqs_cos.target == exir_ops.edge.aten.slice_copy.Tensor
    ):
        full_freqs_cos = freqs_cos.args[0]
        start_pos = freqs_cos.args[2]
        full_freqs_sin = freqs_sin.args[0]
        freqs_cos = full_freqs_cos
        freqs_sin = full_freqs_sin
    else:
        start_pos = 0

    _replace_hf_rope(
        graph_module, xq, xk, freqs_cos, freqs_sin, start_pos, xq_out, xk_out
    )


def _replace_hf_rope(
    graph_module, xq, xk, freqs_cos, freqs_sin, start_pos, xq_out, xk_out
):
    with graph_module.graph.inserting_before(xq_out):
        rotary_emb_node = graph_module.graph.create_node(
            "call_function",
            exir_ops.edge.et_vk.apply_rotary_emb_hf.default,
            args=(xq, xk, freqs_cos, freqs_sin, start_pos),
        )

    with graph_module.graph.inserting_after(rotary_emb_node):
        getitem_0 = graph_module.graph.create_node(
            "call_function",
            operator.getitem,
            args=(rotary_emb_node, 0),
        )
        getitem_1 = graph_module.graph.create_node(
            "call_function",
            operator.getitem,
            args=(rotary_emb_node, 1),
        )

    if hasattr(xq_out, "meta") and "val" in xq_out.meta:
        getitem_0.meta["val"] = xq_out.meta["val"]
    if hasattr(xk_out, "meta") and "val" in xk_out.meta:
        getitem_1.meta["val"] = xk_out.meta["val"]

    xq_out.replace_all_uses_with(getitem_0)
    xk_out.replace_all_uses_with(getitem_1)


def _is_call(node: object, target, nargs: int) -> TypeGuard[Node]:
    return isinstance(node, Node) and node.target == target and len(node.args) == nargs


def _rotation_from_cos_mul(direct: Node, cos: Node):
    """Match x*cos + cat([-x[..., D/2:], x[..., :D/2]], -1)*sin."""
    aten = exir_ops.edge.aten
    if (
        not _is_call(direct, aten.mul.Tensor, 2)
        or not isinstance(direct.args[0], Node)
        or direct.args[1] is not cos
        or len(direct.users) != 1
    ):
        return None
    x = direct.args[0]
    value = x.meta.get("val")
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 4
        or value.dtype != torch.float32
    ):
        return None
    dim = value.shape[-1]
    if not isinstance(dim, int) or dim <= 0 or dim % 8:
        return None

    add = next(iter(direct.users))
    if (
        not _is_call(add, aten.add.Tensor, 2)
        or add.args[0] is not direct
        or add.kwargs.get("alpha", 1) != 1
    ):
        return None
    rotated = add.args[1]
    if not _is_call(rotated, aten.mul.Tensor, 2):
        return None
    cat, sin = rotated.args
    if not _is_call(cat, aten.cat.default, 2) or cat.args[1:] not in ((-1,), (3,)):
        return None
    parts = cat.args[0]
    if not isinstance(parts, (tuple, list)) or len(parts) != 2:
        return None
    neg, first = parts
    if not _is_call(neg, aten.neg.default, 1):
        return None
    second = neg.args[0]
    for part, start, end in ((first, 0, dim // 2), (second, dim // 2, sys.maxsize)):
        if (
            not isinstance(part, Node)
            or part.target != aten.slice_copy.Tensor
            or part.args not in ((x, 3, start, end), (x, 3, start, end, 1))
            or part.kwargs
        ):
            return None
    nodes = [direct, first, second, neg, cat, rotated]
    if any(len(n.users) != 1 for n in nodes):
        return None
    return x, sin, add, [*nodes, add]


def _duplicated_phase_tables(cos: Node, sin: Node) -> bool:
    # The Vulkan shader indexes the first half of each table for both halves of x.
    aten = exir_ops.edge.aten
    if (
        not _is_call(cos, aten.cos.default, 1)
        or not _is_call(sin, aten.sin.default, 1)
        or cos.args != sin.args
    ):
        return False
    angles = cos.args[0]
    if not _is_call(angles, aten.cat.default, 2) or angles.args[1:] not in (
        (-1,),
        (2,),
    ):
        return False
    halves = angles.args[0]
    return (
        isinstance(halves, (tuple, list))
        and len(halves) == 2
        and halves[0] is halves[1]
    )


@register_pattern_detector("hf_rope_qk")
def find_hf_rope_qk(cos: Node) -> Optional[PatternMatch]:
    unsqueeze = exir_ops.edge.aten.unsqueeze_copy.default
    if not _is_call(cos, unsqueeze, 2) or cos.args[1] != 2 or len(cos.users) != 2:
        return None
    first, second = (_rotation_from_cos_mul(user, cos) for user in cos.users)
    if first is None or second is None:
        return None
    q, sin, q_out, q_nodes = first
    k, k_sin, k_out, k_nodes = second
    if (
        sin is not k_sin
        or not _is_call(sin, unsqueeze, 2)
        or sin.args[1] != 2
        or len(sin.users) != 2
    ):
        return None
    if k_out < q_out:
        q, k, q_out, k_out = k, q, k_out, q_out
    if k > q_out:
        return None
    cos_table, sin_table = cos.args[0], sin.args[0]
    if (
        not isinstance(cos_table, Node)
        or not isinstance(sin_table, Node)
        or not _duplicated_phase_tables(cos_table, sin_table)
    ):
        return None

    # The kernel dispatches over [sequence, query heads, head_dim] at batch 1.
    q_shape, k_shape = q.meta["val"].shape, k.meta["val"].shape
    if not all(
        statically_known_true(ok)
        for ok in (
            q_shape[0] == 1,
            k_shape[0] == 1,
            q_shape[1] == k_shape[1],
            q_shape[2] >= k_shape[2],
            q_shape[3] == k_shape[3],
        )
    ):
        return None
    table = cos_table.meta.get("val")
    if (
        not isinstance(table, torch.Tensor)
        or table.ndim != 3
        or table.dtype != torch.float32
        or not all(
            statically_known_true(a == b)
            for a, b in zip(table.shape, (1, q_shape[1], q_shape[3]))
        )
    ):
        return None
    return PatternMatch(
        [q, k, cos_table, sin_table], [q_out, k_out], [cos, sin, *q_nodes, *k_nodes]
    )


@register_pattern_replacement("hf_rope_qk")
def replace_hf_rope_qk(
    ep: ExportedProgram, graph_module: torch.fx.GraphModule, match: PatternMatch
):
    q, k, cos, sin = match.input_nodes
    q_out, k_out = match.output_nodes
    with graph_module.graph.inserting_before(q_out):
        tables = []
        for table in (cos, sin):
            squeezed = graph_module.graph.call_function(
                exir_ops.edge.aten.squeeze_copy.dims, (table, [0])
            )
            squeezed.meta["val"] = table.meta["val"].squeeze(0)
            tables.append(squeezed)
    _replace_hf_rope(graph_module, q, k, *tables, 0, q_out, k_out)

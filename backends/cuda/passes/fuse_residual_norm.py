# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Graph Transformation Pass for a decoder layer's residual norms.

Rewrites, for at most 16 rows on SM100 and SM103,

    y = residual + rms_norm(update).to(bf16)
    x = rms_norm(y).to(bf16)

with FP32 gains and FP32 norms, into ``triton::residual_rms_norm``, which
returns the same ``y`` and ``x`` from one read of each row. ``y`` keeps its
other users: the next residual addition and any captured hidden state.

Where ``x`` only feeds a native NVFP4 gate/up projection with a static
activation scale, whose output only feeds such a small-M down projection, the
whole chain becomes ``triton::nvfp4_residual_mlp``, which saves up to two
launches that only quantize a projection's input.
"""

import math
import operator

import torch
from executorch.backends.cuda.passes.lower_offgraph_kv import _call, _cast_source
from executorch.backends.cuda.triton.kernels.nvfp4_small_m_gemm import SMALL_M_BUCKETS
from executorch.backends.cuda.triton.kernels.nvfp4_tuning import is_sm100
from executorch.backends.cuda.triton.kernels.residual_norm import MAX_ROWS
from executorch.exir.dialects._ops import ops as exir_ops
from torch.fx import GraphModule
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.passes.infra.pass_base import PassBase, PassResult

_ADD = exir_ops.edge.aten.add.Tensor
_RMS_NORM = exir_ops.edge.aten.rms_norm.default
_VIEW = exir_ops.edge.aten.view_copy.default


def _fp32_rms_norm(node):
    """``(x, gain, eps)`` when ``node`` is the BF16 rounding of the FP32
    ``rms_norm`` of a BF16 ``x`` with an FP32 gain, and nothing else reads the
    values in between."""
    norm = _cast_source(node, torch.bfloat16)
    if not _call(norm, _RMS_NORM) or len(norm.args) != 4 or len(norm.users) != 1:
        return None
    wide, shape, gain, eps = norm.args
    x = _cast_source(wide, torch.float32)
    if x is None or gain is None or eps is None or len(wide.users) != 1:
        return None
    value = x.meta["val"]
    if (
        value.dtype != torch.bfloat16
        or gain.meta["val"].dtype != torch.float32
        or list(shape) != [value.shape[-1]]
    ):
        return None
    return x, gain, eps


def _residual_addition(node):
    """``(residual, *_fp32_rms_norm(update))`` when ``node`` adds a normed
    update that nothing else reads to a residual of its shape and dtype."""
    if not _call(node, _ADD) or node.kwargs:
        return None
    value = node.meta["val"]
    for residual, update in (node.args, node.args[::-1]):
        norm = _fp32_rms_norm(update) if len(update.users) == 1 else None
        if norm is not None and all(
            n.meta["val"].shape == value.shape and n.meta["val"].dtype == value.dtype
            for n in (residual, update)
        ):
            return residual, *norm
    return None


def _only_reader(node):
    """The one node that reads ``node``, looking through views, else None."""
    while len(node.users) == 1:
        (user,) = node.users
        if not _call(user, _VIEW):
            return user
        node = user
    return None


def _static_mlp(x):
    """``(down, weights)`` when only the static NVFP4 MLP of
    ``nvfp4_residual_mlp`` reads ``x``: its last node and the op's weight
    arguments."""
    gate_up = _only_reader(x)
    edge = exir_ops.edge.triton
    if not _call(gate_up, edge.nvfp4_nvfp4_gate_up.default):
        return None
    down = _only_reader(gate_up)
    small_m = [
        getattr(edge, f"nvfp4_nvfp4_small_m_m{b}").default
        for b in SMALL_M_BUCKETS
        if b <= MAX_ROWS
    ]
    if not _call(down, *small_m) or len(gate_up.args) != 5 or gate_up.kwargs:
        return None
    weights = (*gate_up.args[1:], *down.args[1:5])
    if None in weights or down.args[7] is not None:
        return None
    return down, weights


class FuseResidualNormPass(PassBase):
    def call(self, graph_module: GraphModule) -> PassResult:
        graph = graph_module.graph
        fused = 0
        for node in list(graph.nodes) if is_sm100() else ():
            pre = _fp32_rms_norm(node)
            addition = _residual_addition(pre[0]) if pre is not None else None
            if addition is None:
                continue
            y, gain, eps = pre
            rows = math.prod(y.meta["val"].shape[:-1])
            if not statically_known_true(rows <= MAX_ROWS):
                continue
            residual, update, update_gain, update_eps = addition
            args = (update, residual, update_gain, gain, update_eps, eps)
            op, last = torch.ops.triton.residual_rms_norm, node
            mlp = _static_mlp(node)
            if mlp is not None:
                op, last = torch.ops.triton.nvfp4_residual_mlp, mlp[0]
                args += mlp[1]
            # Every operand exists by the last node replaced, and the other
            # readers of y must follow it.
            wide = node.args[0].args[0]
            if any(user < last for user in y.users if user is not wide):
                continue
            with graph.inserting_before(last):
                both = graph.call_function(op.default, args)
                both.meta["val"] = y.meta["val"], last.meta["val"]
                for i, old in enumerate((y, last)):
                    new = graph.call_function(operator.getitem, (both, i))
                    new.meta["val"] = old.meta["val"]
                    # The replaced chain keeps reading y until it is erased.
                    old.replace_all_uses_with(
                        new, lambda user, wide=wide: user is not wide
                    )
            fused += 1
        if fused:
            graph.eliminate_dead_code()
            graph_module.recompile()
        return PassResult(graph_module, bool(fused))

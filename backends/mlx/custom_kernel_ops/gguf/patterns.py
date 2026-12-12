#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#

"""MLX pattern handlers for GGUF-quantized weights.

``ExportableGGUFTensor`` (extension/llm/export/gguf.py) lowers a quantized
linear/embedding to::

    linear(x, torchao::dequantize_gguf(weight, ggml_type, out_dtype), bias)
    embedding(torchao::dequantize_gguf(weight, ggml_type, out_dtype), indices)

These handlers match that ``dequantize_gguf -> linear/embedding`` subgraph and
lower it without materializing the dequantized weight:

* **Q4_K** / **Q5_K** -> MLX-native repack path by default; the fused custom
  Metal kernels in :mod:`.q4k` / :mod:`.q5k` when ``ET_MLX_EMIT_DIRECT_GGUF=1``.
* **Q6_K** -> MLX-native repack path when its sub-blocks merge to an
  MLX-supported group size (>= 32), else the fused kernels in :mod:`.q6k`;
  ``ET_MLX_EMIT_DIRECT_GGUF=1`` forces fused.

The K-quants cover linear and embedding. Q4_1 and Q8_0 linear use native
MLX group-32 affine matmul regardless of the direct-kernel setting.

Other quant types are left unmatched (the caller is expected to convert them to a
torchao ``Int4Tensor`` / ``IntxUnpackedToInt8Tensor`` first).

Importing this module registers the patterns as a side effect.
"""

from __future__ import annotations

from functools import partial
from typing import Optional, Tuple

import torch
from executorch.backends.mlx.builder.op_helpers import (
    emit_if_else,
    emit_product,
    emit_shape,
    get_aten_target,
)
from executorch.backends.mlx.builder.op_registry import PatternHandler, REGISTRY
from executorch.backends.mlx.builder.program_builder import MLXProgramBuilder
from executorch.backends.mlx.builder.slot_manager import Slot
from executorch.backends.mlx.custom_kernel_ops.gguf.q4k.common import Q4K_BLOCK_BYTES
from executorch.backends.mlx.custom_kernel_ops.gguf.q5k.common import Q5K_BLOCK_BYTES
from executorch.backends.mlx.custom_kernel_ops.gguf.q6k.common import Q6K_BLOCK_BYTES
from executorch.backends.mlx.custom_kernel_ops.gguf.repack_mlx import Q4_1, Q8_0
from executorch.backends.mlx.pattern_utils import has_single_user, match_target
from executorch.backends.mlx.serialization.mlx_graph_schema import IntOrVid, ReshapeNode
from torch.export.exported_program import ExportedProgram
from torch.fx.node import Node
from torch.utils._sympy.value_ranges import bound_sympy

# Quant types each pattern can lower (MLX-native repack by default, or fused
# custom Metal kernels via ``ET_MLX_EMIT_DIRECT_GGUF=1``).
_EMBEDDING_TYPES = {"q4_k", "q5_k", "q6_k"}
_AFFINE_LINEAR_FORMATS = {fmt.ggml_type: fmt for fmt in (Q4_1, Q8_0)}
_LINEAR_TYPES = _EMBEDDING_TYPES | _AFFINE_LINEAR_FORMATS.keys()

_BLOCK_BYTES = {
    "q4_1": 20,
    "q8_0": 34,
    "q4_k": Q4K_BLOCK_BYTES,
    "q5_k": Q5K_BLOCK_BYTES,
    "q6_k": Q6K_BLOCK_BYTES,
}


def _blob_lowers(weight_node: Node, ggml_type: str) -> bool:
    """Whether the raw GGUF blob has a shape every lowering path can consume.

    Mirrors the checks each ``emit_*`` makes before touching the blob: 2-D
    ``(rows, row_bytes)``, statically shaped, a whole number of super-blocks per
    row. Deliberately shape-only, so it holds for both the fused-kernel and the
    MLX-native repack path (which one runs depends on ET_MLX_EMIT_DIRECT_GGUF).
    """
    val = weight_node.meta.get("val", None)
    if val is None or val.dim() != 2:
        return False
    rows, row_bytes = val.shape
    if not isinstance(rows, int) or not isinstance(row_bytes, int):
        return False
    return row_bytes % _BLOCK_BYTES[ggml_type] == 0


def parse_dequantize_gguf_node(
    node: Node,
) -> Optional[Tuple[Node, str, torch.dtype]]:
    """Parse a ``torchao::dequantize_gguf`` node.

    Returns ``(weight_node, ggml_type, output_dtype)`` or ``None`` if ``node`` is
    not a ``dequantize_gguf`` node (or the op isn't registered).
    """
    try:
        import executorch.extension.llm.export.gguf  # noqa: F401  registers the op
    except ImportError:
        return None

    if get_aten_target(node.target) is not torch.ops.torchao.dequantize_gguf.default:
        return None

    weight = node.args[0]
    ggml_type = node.args[1]
    output_dtype = torch.bfloat16
    if len(node.args) > 2:
        output_dtype = node.args[2]
    elif "output_dtype" in node.kwargs:
        output_dtype = node.kwargs["output_dtype"]
    return weight, ggml_type, output_dtype


@REGISTRY.register_pattern(name="GGUF_QUANTIZED_LINEAR")
class GGUFQuantizedLinearHandler(PatternHandler):
    """Lower ``dequantize_gguf + linear`` to a fused quantized matmul.

    Matches ``linear(x, dequantize_gguf(weight, ggml_type, out_dtype), bias)``
    and dispatches on ``ggml_type``: Q6_K / Q5_K / Q4_K -> custom Metal kernels in
    :mod:`.q6k` / :mod:`.q5k` / :mod:`.q4k`.
    """

    def __init__(self, head, body, weight, ggml_type, output_dtype, can_be_empty):
        super().__init__(head, body)
        self.weight = weight
        self.ggml_type = ggml_type
        self.output_dtype = output_dtype
        self.can_be_empty = can_be_empty

    @classmethod
    def maybe_create(cls, ep: ExportedProgram, head: Node):
        if not match_target(head, torch.ops.aten.linear.default):
            return None
        if len(head.args) < 2 or not isinstance(head.args[1], Node):
            return None
        dequant = head.args[1]
        if not has_single_user(dequant):
            return None
        parsed = parse_dequantize_gguf_node(dequant)
        if parsed is None:
            return None
        weight, ggml_type, output_dtype = parsed
        if ggml_type not in _LINEAR_TYPES:
            return None
        # Export's public bounds include 0/1; the tracing ShapeEnv can exclude them.
        can_be_empty = not all(
            (
                bound_sympy(dim.node.expr, ep.range_constraints).lower > 0
                if isinstance(dim, torch.SymInt)
                else dim > 0
            )
            for dim in head.args[0].meta["val"].shape[:-1]
        )
        return cls(head, [dequant], weight, ggml_type, output_dtype, can_be_empty)

    def supported(self, P: MLXProgramBuilder, n: Node) -> bool:
        return _blob_lowers(self.weight, self.ggml_type)

    def __call__(self, P: MLXProgramBuilder, n: Node) -> Slot:
        assert n == self.head
        x_node = n.args[0]
        bias_node = n.args[2] if len(n.args) > 2 else None
        if self.ggml_type in _AFFINE_LINEAR_FORMATS:
            from executorch.backends.mlx.custom_kernel_ops.gguf.q4k.linear_mlx_native import (
                emit_linear as emit_affine_linear,
            )

            emit_linear = partial(
                emit_affine_linear, fmt=_AFFINE_LINEAR_FORMATS[self.ggml_type]
            )
        elif self.ggml_type == "q6_k":
            from executorch.backends.mlx.custom_kernel_ops.gguf.q6k.linear import (
                emit_linear,
            )
        elif self.ggml_type == "q5_k":
            from executorch.backends.mlx.custom_kernel_ops.gguf.q5k.linear import (
                emit_linear,
            )
        else:  # q4_k
            from executorch.backends.mlx.custom_kernel_ops.gguf.q4k.linear import (
                emit_linear,
            )
        if not self.can_be_empty:
            return emit_linear(P, n, x_node, self.weight, bias_node)
        x_slot = P.slot_map([x_node])[0]
        out = P.make_or_get_slot(n)
        leading = emit_shape(P, x_node, x_slot, end_dim=-1)
        # An empty context has no values to compute; avoid launching GGUF kernels.
        emit_if_else(
            P,
            emit_product(P, leading),
            emit_then=lambda: emit_linear(P, n, x_node, self.weight, bias_node),
            emit_else=lambda: P.emit(
                ReshapeNode(
                    x=P.slot_to_tid(x_slot),
                    out=P.slot_to_tid(out),
                    shape=leading + [IntOrVid.from_literal(n.meta["val"].shape[-1])],
                )
            ),
        )
        return out


@REGISTRY.register_pattern(name="GGUF_QUANTIZED_EMBEDDING")
class GGUFQuantizedEmbeddingHandler(PatternHandler):
    """Lower ``dequantize_gguf + embedding`` to a quantized gather.

    Matches ``embedding(dequantize_gguf(weight, ggml_type, out_dtype), indices)``
    and dispatches on ``ggml_type``: Q6_K / Q5_K / Q4_K -> custom Metal gather
    kernels in :mod:`.q6k` / :mod:`.q5k` / :mod:`.q4k`.
    """

    def __init__(self, head, body, weight, ggml_type, output_dtype):
        super().__init__(head, body)
        self.weight = weight
        self.ggml_type = ggml_type
        self.output_dtype = output_dtype

    @classmethod
    def maybe_create(cls, ep: ExportedProgram, head: Node):
        if not match_target(head, torch.ops.aten.embedding.default):
            return None
        if len(head.args) < 2 or not isinstance(head.args[0], Node):
            return None
        dequant = head.args[0]
        if not has_single_user(dequant):
            return None
        parsed = parse_dequantize_gguf_node(dequant)
        if parsed is None:
            return None
        weight, ggml_type, output_dtype = parsed
        if ggml_type not in _EMBEDDING_TYPES:
            return None
        return cls(head, [dequant], weight, ggml_type, output_dtype)

    def supported(self, P: MLXProgramBuilder, n: Node) -> bool:
        return _blob_lowers(self.weight, self.ggml_type)

    def __call__(self, P: MLXProgramBuilder, n: Node) -> Slot:
        assert n == self.head
        # A table without rows has no row to clamp a bad token id to.
        # supported() accepts it on purpose: declining the pattern would leave
        # dequantize_gguf on the CPU, which has no kernel for it, so export
        # stops here with a clear error instead.
        if self.weight.meta["val"].shape[0] == 0:
            raise ValueError("gguf embedding: the weight has no rows")
        indices_node = n.args[1]
        if self.ggml_type == "q6_k":
            from executorch.backends.mlx.custom_kernel_ops.gguf.q6k.embedding import (
                emit_embedding,
            )
        elif self.ggml_type == "q5_k":
            from executorch.backends.mlx.custom_kernel_ops.gguf.q5k.embedding import (
                emit_embedding,
            )
        else:  # q4_k
            from executorch.backends.mlx.custom_kernel_ops.gguf.q4k.embedding import (
                emit_embedding,
            )
        return emit_embedding(P, n, self.weight, indices_node, self.output_dtype)

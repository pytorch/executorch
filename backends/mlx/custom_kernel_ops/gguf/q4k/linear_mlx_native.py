#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#

"""GGUF linear lowering via MLX's native affine quantized matmul."""

from __future__ import annotations

from typing import Optional

import torch
from executorch.backends.mlx.builder.op_helpers import torch_dtype_to_scalar_type
from executorch.backends.mlx.builder.program_builder import MLXProgramBuilder
from executorch.backends.mlx.builder.slot_manager import Slot
from executorch.backends.mlx.custom_kernel_ops.gguf.repack_mlx import (
    GgufMlxFormat,
    Q4_K,
    repack_mlx,
)
from executorch.backends.mlx.serialization.mlx_graph_schema import (
    AddNode,
    AsTypeNode,
    QuantizedMatmulNode,
)
from torch.fx.node import Node


def emit_linear(
    P: MLXProgramBuilder,
    head: Node,
    x_node: Node,
    weight_node: Node,
    bias_node: Optional[Node],
    *,
    fmt: GgufMlxFormat = Q4_K,
) -> Slot:
    """Lower a GGUF linear to the existing MLX affine quantized matmul."""
    input_dtype = x_node.meta["val"].dtype
    w_slot, scales_slot, biases_slot, group_size = repack_mlx(
        P, weight_node, fmt, scale_dtype=input_dtype
    )
    x_slot, bias_slot = P.slot_map([x_node, bias_node])
    compute_dtype = torch.promote_types(
        input_dtype, fmt.affine_compute_dtype or input_dtype
    )
    if input_dtype == torch.float16 and compute_dtype == torch.float32:
        # Compact Q8_0 parameters must not switch an FP16 input to FP16 math.
        _, promoted_x = P.make_tmp_slot()
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(x_slot),
                out=P.slot_to_tid(promoted_x),
                scalar_type=torch_dtype_to_scalar_type(compute_dtype),
            )
        )
        x_slot = promoted_x

    out = P.make_or_get_slot(head)
    P.emit(
        QuantizedMatmulNode(
            x=P.slot_to_tid(x_slot),
            w=P.slot_to_tid(w_slot),
            scales=P.slot_to_tid(scales_slot),
            biases=P.slot_to_tid(biases_slot),
            out=P.slot_to_tid(out),
            group_size=group_size,
            bits=fmt.bits,
            mode="affine",
            transpose=True,
        )
    )

    if bias_node is not None:
        P.emit(
            AddNode(
                a=P.slot_to_tid(out),
                b=P.slot_to_tid(bias_slot),
                out=P.slot_to_tid(out),
            )
        )

    out_dtype = head.meta["val"].dtype
    if out_dtype != compute_dtype:
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(out),
                out=P.slot_to_tid(out),
                scalar_type=torch_dtype_to_scalar_type(out_dtype),
            )
        )

    return out

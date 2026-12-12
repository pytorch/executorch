# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable

import torch
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.cortex_m.passes.activation_fusion_pass import (
    FUSED_ACTIVATION_META,
)
from executorch.backends.cortex_m.utils import _ACTIVATION_FNS, build_activation_lut
from executorch.backends.transforms.fuse_elementwise_to_lut import (
    QuantizedElementwiseToLUTPass,
)
from executorch.exir.dialects._ops import ops as exir_ops
from torch.export import ExportedProgram
from torch.fx import Node


class FuseQuantizedElementwiseToLUTPass(QuantizedElementwiseToLUTPass):
    """Use the shared region search with Cortex-M table and rounding semantics."""

    def __init__(self, exported_program: ExportedProgram) -> None:
        super().__init__(
            exported_program,
            exir_ops.edge.cortex_m.quantized_activation.default,
            set(_ACTIVATION_FNS),
            {
                exir_ops.edge.aten.add.Tensor,
                exir_ops.edge.aten.sub.Tensor,
                exir_ops.edge.aten.mul.Tensor,
                exir_ops.edge.aten.div.Tensor,
                exir_ops.edge.aten.clamp.default,
                exir_ops.edge.aten.minimum.default,
                exir_ops.edge.aten.maximum.default,
            },
            quantize_op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            dequantize_op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            clamp_op=exir_ops.edge.aten.clamp.default,
            qparams_from_node=lambda node: QuantArgs.from_operator(
                node.target, node.args
            ),
            supported_dtypes=(torch.int8, torch.float32, torch.float64),
            quantized_dtypes=((torch.int8, torch.int8),),
        )

    def _is_supported_node(self, node: Node) -> bool:
        # A fused activation exists only in the producer's output qparams.
        return not node.meta.get(FUSED_ACTIVATION_META) and super()._is_supported_node(
            node
        )

    def generate_table_values(
        self,
        torch_op: Callable[[torch.Tensor], torch.Tensor],
        in_quantargs: QuantArgs,
        out_quantargs: QuantArgs,
    ) -> tuple[torch.Tensor, int]:
        return (
            build_activation_lut(
                None,
                in_quantargs.get_scale_per_tensor(),
                in_quantargs.get_zp_per_tensor(),
                out_quantargs.get_scale_per_tensor(),
                out_quantargs.get_zp_per_tensor(),
                activation_fn=torch_op,
                output_qmin=out_quantargs.qmin,
                output_qmax=out_quantargs.qmax,
            ),
            0,
        )

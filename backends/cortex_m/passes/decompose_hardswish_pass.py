# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import logging

import executorch.backends.cortex_m.ops.operators  # noqa: F401

import torch
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.cortex_m.passes.activation_fusion_pass import (
    ActivationFusionPass,
)

from executorch.backends.cortex_m.utils import has_qparams, quantize_val

from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass
from torch.fx import GraphModule, Node
from torch.fx.passes.infra.pass_manager import PassResult

logger = logging.getLogger(__name__)


class DecomposeHardswishPass(ExportPass):
    """
    Decomposes hardswish like

        hardswish(x) = x * (clamp(x, -3, 3) + 3)/6

    where the add and division is implemented by modifying the quantization
    parameters similar to hardsigmoid in the activation_fusion_pass. This pass
    assumes the quantized hardswish input has already been clamped to
    [-3, inf): either ActivationFusionPass fused the synthetic lower clamp into
    the producer or ClampHardswishPass left the standalone clamp in the graph,
    so this pass only needs to add the upper clamp at 3.
    """

    TARGETS = {
        exir_ops.edge.aten.hardswish.default,
    }

    SUPPORTED_INPUT_OPS = ActivationFusionPass.FUSE_OPS | {
        exir_ops.edge.aten.clamp.default,
    }

    def _get_input_quant_dict(
        self, node: Node, input_node: Node
    ) -> dict[str, float | int] | None:
        if not has_qparams(input_node) or not has_qparams(node):
            logger.warning(
                f"Cannot decompose hardswish {node.name} as the pattern wasn't quantized properly."
            )
            return None

        input_quant_dict = input_node.meta["output_qparams"][0]._asdict()
        scale = input_quant_dict["scale"]
        zero_point = input_quant_dict["zp"]
        qmin = input_quant_dict["qmin"]
        qmax = input_quant_dict["qmax"]
        if not isinstance(scale, float) or not isinstance(zero_point, int):
            logger.warning(
                f"Cannot decompose hardswish {node.name} as quantization parameters are not per tensor."
            )
            return None

        quantized_neg_three = int(quantize_val(-3, scale, zero_point, qmin, qmax))
        if input_node.target == exir_ops.edge.aten.clamp.default:
            clamp_min = input_node.args[1] if len(input_node.args) > 1 else None
            if not isinstance(clamp_min, int):
                logger.warning(
                    f"Cannot decompose hardswish {node.name} as clamp input node {input_node.name} is not quantized."
                )
                return None
            if clamp_min != quantized_neg_three:
                logger.warning(
                    f"Cannot decompose hardswish {node.name} as clamp input node {input_node.name} is not the quantized -3 lower clamp."
                )
                return None
        elif quantized_neg_three != qmin:
            logger.warning(
                f"Cannot decompose hardswish {node.name} as input node {input_node.name} was not clamped to [-3, inf)."
            )
            return None

        return input_quant_dict

    def call(self, graph_module: GraphModule) -> PassResult:
        modified = False
        nodes_to_erase: list[Node] = []

        for node in list(graph_module.graph.nodes):
            if node.op != "call_function" or node.target not in self.TARGETS:
                continue

            input_node = node.args[0]
            if (
                input_node.op != "call_function"
                or input_node.target not in self.SUPPORTED_INPUT_OPS
            ):
                logger.warning(
                    f"Cannot decompose hardswish {node.name} as input node {input_node.name} is not supported."
                )
                continue
            if len(input_node.users.values()) > 1:
                logger.warning(
                    f"Cannot decompose hardswish {node.name} as input node {input_node.name} has multiple users."
                )
                continue

            input_quant_dict = self._get_input_quant_dict(node, input_node)
            if input_quant_dict is None:
                continue

            scale = input_quant_dict["scale"]
            zero_point = input_quant_dict["zp"]
            qmin = input_quant_dict["qmin"]
            qmax = input_quant_dict["qmax"]
            shift = max(1, round(3 / scale))
            # Leave unrepresentable CMSIS-NN offsets for the following LUT pass.
            if not -128 <= zero_point - shift <= 127:
                continue

            # Create min node
            with graph_module.graph.inserting_after(input_node):
                minimum_node = graph_module.graph.create_node(
                    "call_function",
                    target=exir_ops.edge.aten.minimum.default,
                    args=(
                        input_node,
                        torch.tensor(
                            min(qmax, max(qmin, zero_point + shift)),
                            dtype=torch.int8,
                        ),
                    ),
                    kwargs={},
                )
                minimum_node.meta = input_node.meta.copy()

            # Create mul node
            with graph_module.graph.inserting_after(minimum_node):
                mul_node = graph_module.graph.create_node(
                    "call_function",
                    target=exir_ops.edge.aten.mul.Tensor,
                    args=(input_node, minimum_node),
                    kwargs={},
                )
                mul_node.meta = node.meta.copy()

            mul_quant_dict = node.meta["input_qparams"][0]._asdict()

            mul_quant_dict_shifted = mul_quant_dict.copy()
            mul_quant_dict_shifted["zp"] -= shift

            output_quant_dict = node.meta["output_qparams"][0]._asdict()
            # Normalize by the represented width so the upper plateau has unit gain.
            output_quant_dict["scale"] *= 2 * shift * scale

            node.meta["input_qparams"][0] = QuantArgs(**mul_quant_dict)
            mul_node.meta["input_qparams"][1] = QuantArgs(**mul_quant_dict_shifted)
            mul_node.meta["output_qparams"][0] = QuantArgs(**output_quant_dict)

            node.replace_all_uses_with(mul_node)
            nodes_to_erase.append(node)
            modified = True

        for node in nodes_to_erase:
            graph_module.graph.erase_node(node)

        if modified:
            graph_module.graph.eliminate_dead_code()
            graph_module.recompile()
            graph_module = super().call(graph_module).graph_module

        return PassResult(graph_module, modified)

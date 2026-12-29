# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import cast, Set, Type

import torch
from executorch.backends.arm._passes import ArmOpTargetedPass
from executorch.backends.arm._passes.arm_pass_utils import (
    cast_mx_bias_to_fp32,
    create_mx_weight_placeholder,
    create_node,
    get_first_fake_tensor,
    get_mxfp_weight_type,
)
from executorch.backends.arm.constants import NHWC_INVERSE_ORDER, NHWC_ORDER
from executorch.backends.arm.tosa.specification import get_context_spec
from executorch.backends.transforms.utils import (
    create_constant_placeholder,
    delete_constant_placeholder,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from torch.export.graph_signature import InputKind
from torch.fx import GraphModule, Node


class RewriteMXFPConv2dPass(ArmOpTargetedPass):
    """Lower MXFP Conv2d through composite TOSA CAST and CONV2D."""

    target_ops = {
        torch.ops.tosa_mxfp.conv2d.default,
        exir_ops.edge.tosa_mxfp.conv2d.default,
    }
    _passes_required_after: Set[Type[ExportPass]] = set()

    def __init__(self, exported_program: torch.export.ExportedProgram, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.exported_program = exported_program

    def _permute_with_meta(
        self,
        graph_module: GraphModule,
        input_node: Node,
        dims: list[int],
        from_node: Node,
    ) -> Node:
        """Insert a permute node and attach FakeTensor metadata.

        Args:
            graph_module (torch.fx.GraphModule): Graph being rewritten.
            input_node (torch.fx.Node): Input node to permute.
            dims (list[int]): Permutation order to apply.
            from_node (torch.fx.Node): Source node used to seed metadata.

        Returns:
            torch.fx.Node: The inserted permute node with updated metadata.

        """
        permuted = create_node(
            graph=graph_module.graph,
            op_target=exir_ops.edge.aten.permute_copy.default,
            args=(input_node, dims),
            kwargs={},
            from_node=from_node,
        )
        permuted.meta["val"] = exir_ops.edge.aten.permute_copy.default(
            get_first_fake_tensor(input_node), dims
        )
        return permuted

    def _create_zero_bias(
        self,
        graph_module: GraphModule,
        node: Node,
        weight_qdata_node: Node,
    ) -> Node:
        """Create a zero bias placeholder for bias-free MXFP Conv2d.

        Args:
            graph_module (torch.fx.GraphModule): Graph being rewritten.
            node (torch.fx.Node): Original MXFP Conv2d node.
            weight_qdata_node (torch.fx.Node): Quantized weight payload node.

        Returns:
            torch.fx.Node: Placeholder node for the inserted zero bias buffer.

        """
        out_channels = get_first_fake_tensor(weight_qdata_node).shape[0]
        bias_data = torch.zeros((out_channels,), dtype=torch.float32)
        with graph_module.graph.inserting_after(weight_qdata_node):
            return create_constant_placeholder(
                self.exported_program,
                graph_module.graph,
                name=f"{node.name}_bias",
                kind=InputKind.BUFFER,
                data=bias_data,
                persistent_buffer=True,
            )

    def _get_conv2d_args(
        self,
        node: torch.fx.Node,
    ) -> tuple[
        Node,
        Node,
        Node,
        Node | None,
        list[int] | tuple[int, int],
        list[int] | tuple[int, int],
        list[int] | tuple[int, int],
        int,
    ]:
        input_node = cast(Node, node.args[0])
        weight_qdata_node = cast(Node, node.args[1])
        weight_scale_node = cast(Node, node.args[2])
        bias_node = cast(
            Node | None,
            node.args[3] if len(node.args) > 3 else node.kwargs.get("bias"),
        )
        stride = cast(
            list[int] | tuple[int, int],
            node.args[4] if len(node.args) > 4 else node.kwargs["stride"],
        )
        padding = cast(
            list[int] | tuple[int, int],
            node.args[5] if len(node.args) > 5 else node.kwargs["padding"],
        )
        dilation = cast(
            list[int] | tuple[int, int],
            node.args[6] if len(node.args) > 6 else node.kwargs["dilation"],
        )
        groups = cast(
            int,
            node.args[7] if len(node.args) > 7 else node.kwargs.get("groups", 1),
        )
        if groups != 1:
            raise ValueError(f"Only groups=1 is supported, got {groups}")
        return (
            input_node,
            weight_qdata_node,
            weight_scale_node,
            bias_node,
            stride,
            padding,
            dilation,
            groups,
        )

    def _create_mx_conv(
        self,
        graph_module: GraphModule,
        node: Node,
        activation: Node,
        payload: Node,
        scales: Node,
        bias: Node | None,
        stride: list[int] | tuple[int, int],
        padding: list[int] | tuple[int, int],
        dilation: list[int] | tuple[int, int],
    ) -> Node:
        mx_type = get_mxfp_weight_type(node)
        mx_type.validate_spec(get_context_spec())
        graph = graph_module.graph
        with graph.inserting_before(node):
            activation = self._permute_with_meta(
                graph_module, activation, list(NHWC_ORDER), node
            )
            shape = get_first_fake_tensor(activation).shape
            weight_shape = get_first_fake_tensor(payload).shape
            pads: list[int | torch.SymInt] = []
            for i in range(2):
                before = padding[i]
                receptive_field = dilation[i] * (weight_shape[i + 1] - 1) + 1
                remainder = (shape[i + 1] + 2 * before - receptive_field) % stride[i]
                after = before - remainder
                if after < 0:
                    # Crop unused trailing pixels before casting to satisfy
                    # TOSA's stride alignment without changing channel blocks.
                    cropped = create_node(
                        graph,
                        exir_ops.edge.aten.slice_copy.Tensor,
                        args=(activation, i + 1, 0, shape[i + 1] + after),
                        kwargs={},
                        from_node=node,
                    )
                    cropped.meta["val"] = exir_ops.edge.aten.slice_copy.Tensor(
                        get_first_fake_tensor(activation),
                        i + 1,
                        0,
                        shape[i + 1] + after,
                    )
                    activation = cropped
                    after = 0
                pads.extend((before, after))
            cast = create_node(
                graph,
                exir_ops.backend.tosa.CAST.default,
                args=(activation,),
                kwargs={"mx_format": mx_type.type_id},
                from_node=node,
            )
            cast.meta["val"] = exir_ops.backend.tosa.CAST.default(
                get_first_fake_tensor(activation), mx_format=mx_type.type_id
            )
            weight = create_mx_weight_placeholder(
                self.exported_program, payload, scales, mx_type
            )
            if bias is None:
                bias = self._create_zero_bias(graph_module, node, payload)
            else:
                bias = cast_mx_bias_to_fp32(graph, bias, node)
            conv = create_node(
                graph,
                exir_ops.backend.tosa.CONV2D.default,
                args=(cast, weight, bias, pads, list(stride), list(dilation), 0.0, 0.0),
                kwargs={"local_bound": False, "acc_type": "FP32"},
                from_node=node,
            )
            conv.meta["val"] = exir_ops.backend.tosa.CONV2D.default(
                cast.meta["val"],
                weight.meta["val"],
                get_first_fake_tensor(bias),
                pads,
                list(stride),
                list(dilation),
                0.0,
                0.0,
                local_bound=False,
                acc_type="FP32",
            )
            return self._permute_with_meta(
                graph_module, conv, list(NHWC_INVERSE_ORDER), node
            )

    def call(self, graph_module: GraphModule):
        """Replace MXFP Conv2d source nodes and remove unused weight storage."""
        modified = False
        graph = graph_module.graph
        weight_components: set[Node] = set()

        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in self.target_ops:
                continue

            modified = True

            (
                input_node,
                weight_qdata_node,
                weight_scale_node,
                bias_node,
                stride,
                padding,
                dilation,
                _groups,
            ) = self._get_conv2d_args(node)
            replacement = self._create_mx_conv(
                graph_module,
                node,
                input_node,
                weight_qdata_node,
                weight_scale_node,
                bias_node,
                stride,
                padding,
                dilation,
            )
            weight_components.update((weight_qdata_node, weight_scale_node))
            node.replace_all_uses_with(replacement)
            graph.erase_node(node)

        if modified:
            graph.eliminate_dead_code()
            for component in weight_components:
                if component.op == "placeholder" and not component.users:
                    delete_constant_placeholder(self.exported_program, component)
            graph_module.recompile()
            graph_module = super().call(graph_module).graph_module

        return PassResult(graph_module, modified)

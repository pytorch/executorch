# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator
from functools import reduce
from typing import cast, Sequence, Set, Type

import torch
from executorch.backends.arm._passes import ArmOpTargetedPass
from executorch.backends.arm._passes.arm_pass_utils import (
    cast_mx_bias_to_fp32,
    create_mx_weight_placeholder,
    create_node,
    get_first_fake_tensor,
    get_mxfp_weight_type,
)
from executorch.backends.arm.tosa.specification import get_context_spec
from executorch.backends.transforms.utils import delete_constant_placeholder
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult


class RewriteMXFPLinearPass(ArmOpTargetedPass):
    """Lower MXFP Linear through composite TOSA CAST and MATMUL_T."""

    target_ops = {
        torch.ops.tosa_mxfp.linear.default,
        exir_ops.edge.tosa_mxfp.linear.default,
    }
    _passes_required_after: Set[Type[ExportPass]] = set()

    def __init__(self, exported_program: torch.export.ExportedProgram, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.exported_program = exported_program

    def _get_linear_args(self, node: torch.fx.Node) -> tuple[
        torch.fx.Node,
        torch.fx.Node,
        torch.fx.Node,
        torch.fx.Node | None,
    ]:
        """Extract the MXFP linear operands from a custom-op node."""
        input_node = cast(torch.fx.Node, node.args[0])
        weight_qdata_node = cast(torch.fx.Node, node.args[1])
        weight_scale_node = cast(torch.fx.Node, node.args[2])
        bias_node = cast(
            torch.fx.Node | None,
            node.args[3] if len(node.args) > 3 else node.kwargs.get("bias"),
        )
        return (
            input_node,
            weight_qdata_node,
            weight_scale_node,
            bias_node,
        )

    def _reshape_with_view(
        self,
        graph_module: torch.fx.GraphModule,
        input_node: torch.fx.Node,
        shape: Sequence[int | torch.SymInt],
        from_node: torch.fx.Node,
    ) -> torch.fx.Node:
        """Insert a ``view_copy`` node and update its fake-tensor metadata."""
        reshaped = create_node(
            graph=graph_module.graph,
            op_target=exir_ops.edge.aten.view_copy.default,
            args=(input_node, shape),
            kwargs={},
            from_node=from_node,
        )
        reshaped.meta["val"] = exir_ops.edge.aten.view_copy.default(
            get_first_fake_tensor(input_node),
            shape,
        )
        return reshaped

    def _create_output_view(
        self,
        graph_module: torch.fx.GraphModule,
        mxfp_linear_node: torch.fx.Node,
        matmul_node: torch.fx.Node,
    ) -> torch.fx.Node:
        """Restore the original linear output shape after block matmul."""
        output_fake = get_first_fake_tensor(mxfp_linear_node)
        output_node = create_node(
            graph=graph_module.graph,
            op_target=exir_ops.edge.aten.view_copy.default,
            args=(matmul_node, list(output_fake.shape)),
            kwargs={},
            from_node=mxfp_linear_node,
        )
        output_node.meta["val"] = exir_ops.edge.aten.view_copy.default(
            get_first_fake_tensor(matmul_node),
            list(output_fake.shape),
        )
        return output_node

    def _create_bias_add(
        self,
        graph_module: torch.fx.GraphModule,
        mxfp_linear_node: torch.fx.Node,
        output_node: torch.fx.Node,
        bias_node: torch.fx.Node,
    ) -> torch.fx.Node:
        """Reshape bias to match output rank and append the final add node."""
        output_fake = get_first_fake_tensor(mxfp_linear_node)
        bias_fake = get_first_fake_tensor(bias_node)
        bias_shape = [1] * (output_fake.dim() - 1) + [output_fake.shape[-1]]
        bias_arg = bias_node

        if tuple(bias_fake.shape) != tuple(bias_shape):
            # Match ranks by prepending singleton dimensions.
            with graph_module.graph.inserting_after(output_node):
                bias_arg = self._reshape_with_view(
                    graph_module,
                    bias_node,
                    bias_shape,
                    mxfp_linear_node,
                )
            with graph_module.graph.inserting_after(bias_arg):
                add_node = create_node(
                    graph=graph_module.graph,
                    op_target=exir_ops.edge.aten.add.Tensor,
                    args=(output_node, bias_arg),
                    kwargs={},
                    from_node=mxfp_linear_node,
                )
        else:
            # Bias already has the right shape, so add it directly.
            with graph_module.graph.inserting_after(output_node):
                add_node = create_node(
                    graph=graph_module.graph,
                    op_target=exir_ops.edge.aten.add.Tensor,
                    args=(output_node, bias_arg),
                    kwargs={},
                    from_node=mxfp_linear_node,
                )
        add_node.meta["val"] = exir_ops.edge.aten.add.Tensor(
            get_first_fake_tensor(output_node),
            get_first_fake_tensor(bias_arg),
        )

        return add_node

    def _rewrite_mxfp_linear_node(
        self,
        graph_module: torch.fx.GraphModule,
        mxfp_linear_node: torch.fx.Node,
    ) -> torch.fx.Node:
        """Rewrite one MXFP linear node to explicit TOSA MXFP ops."""
        graph = graph_module.graph
        (
            input_node,
            weight_qdata_node,
            weight_scale_node,
            bias_node,
        ) = self._get_linear_args(mxfp_linear_node)

        with graph.inserting_before(mxfp_linear_node):
            matmul_node = self._create_composite_matmul(
                graph_module,
                mxfp_linear_node,
                input_node,
                weight_qdata_node,
                weight_scale_node,
            )

        with graph.inserting_after(matmul_node):
            output_node = self._create_output_view(
                graph_module, mxfp_linear_node, matmul_node
            )
        if bias_node is None:
            return output_node
        with graph.inserting_before(output_node):
            bias_node = cast_mx_bias_to_fp32(graph, bias_node, mxfp_linear_node)
        return self._create_bias_add(
            graph_module, mxfp_linear_node, output_node, bias_node
        )

    def _create_composite_matmul(
        self,
        graph_module: torch.fx.GraphModule,
        source: torch.fx.Node,
        activation: torch.fx.Node,
        payload_node: torch.fx.Node,
        scales_node: torch.fx.Node,
    ) -> torch.fx.Node:
        tensor_type = get_mxfp_weight_type(source)
        spec = get_context_spec()
        tensor_type.validate_spec(spec)
        if not spec.support_extension("matmul_t"):
            raise ValueError("Composite MXFP Linear requires +matmul_t")
        value = get_first_fake_tensor(activation)
        batches = reduce(operator.mul, value.shape[:-1], 1)
        activation = self._reshape_with_view(
            graph_module, activation, [1, batches, value.shape[-1]], source
        )
        graph = graph_module.graph
        mx = create_node(
            graph,
            exir_ops.backend.tosa.CAST.default,
            args=(activation,),
            kwargs={"mx_format": tensor_type.type_id},
            from_node=source,
        )
        mx.meta["val"] = exir_ops.backend.tosa.CAST.default(
            get_first_fake_tensor(activation), mx_format=tensor_type.type_id
        )
        weight_node = create_mx_weight_placeholder(
            self.exported_program, payload_node, scales_node, tensor_type
        )
        matmul = create_node(
            graph,
            exir_ops.backend.tosa.MATMUL_T.default,
            args=(mx, weight_node),
            kwargs={},
            from_node=source,
        )
        matmul.meta["val"] = exir_ops.backend.tosa.MATMUL_T.default(
            mx.meta["val"], weight_node.meta["val"]
        )
        return matmul

    def call(self, graph_module: torch.fx.GraphModule):
        modified = False
        graph = graph_module.graph
        weight_components: set[torch.fx.Node] = set()

        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in self.target_ops:
                continue

            modified = True
            weight_components.update(node.args[1:3])
            replacement = self._rewrite_mxfp_linear_node(graph_module, node)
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
